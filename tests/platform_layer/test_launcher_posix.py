"""Real POSIX tests for ``platform_layer.launcher_posix`` locks, identity, signals, and port ownership."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from topdown_agent.platform_layer import launcher_posix

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc and POSIX tests")


def test_instance_lock_refuses_second_holder_and_recovers_after_sigkill(tmp_path: Path) -> None:
    lock_file = tmp_path / "launcher.lock"
    ready = tmp_path / "ready"
    holder_script = textwrap.dedent(
        """
        import sys, time
        from pathlib import Path
        from topdown_agent.platform_layer.launcher_posix import acquire_instance_lock
        lock = acquire_instance_lock(Path(sys.argv[1]))
        assert lock is not None
        Path(sys.argv[2]).write_text("1", encoding="utf-8")
        time.sleep(60)
        """
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_script, str(lock_file), str(ready)],
        cwd=str(Path(__file__).resolve().parents[2]),
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready.exists():
            assert proc.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)

        assert launcher_posix.is_instance_locked(lock_file) is True
        assert launcher_posix.acquire_instance_lock(lock_file) is None
    finally:
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)

    # Stale lock file remains on disk, but kernel released flock immediately on SIGKILL.
    assert lock_file.exists()
    assert launcher_posix.is_instance_locked(lock_file) is False
    lock = launcher_posix.acquire_instance_lock(lock_file)
    assert lock is not None
    lock.release()


def test_verify_and_terminate_verified_group_guards_pid_reuse_and_kills_own_child(tmp_path: Path) -> None:
    log_file = tmp_path / "sleeper.log"
    proc = launcher_posix.spawn_service_process(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        env={"PATH": "/usr/bin:/bin"},
        cwd=tmp_path,
        log_path=log_file,
    )
    try:
        ident = launcher_posix.capture_process_identity(proc.pid, cmdline_marker="time.sleep(60)")
        assert ident is not None
        assert launcher_posix.verify_process_identity(ident) is True

        # Wrong start_ticks or wrong cmdline (PID reuse) must fail verification and refuse signalling.
        wrong_ticks = launcher_posix.ProcessIdentity(
            pid=ident.pid,
            pgid=ident.pgid,
            start_ticks=(ident.start_ticks or 0) + 99999,
            boot_id=ident.boot_id,
            pid_ns=ident.pid_ns,
            cmdline_marker=ident.cmdline_marker,
        )
        assert launcher_posix.verify_process_identity(wrong_ticks) is False
        assert launcher_posix.terminate_verified_group(wrong_ticks, grace_seconds=0.5) == "already_stopped"
        assert proc.poll() is None

        wrong_cmd = launcher_posix.ProcessIdentity(
            pid=ident.pid,
            pgid=ident.pgid,
            start_ticks=ident.start_ticks,
            boot_id=ident.boot_id,
            pid_ns=ident.pid_ns,
            cmdline_marker="some-other-program",
        )
        assert launcher_posix.verify_process_identity(wrong_cmd) is False
        assert proc.poll() is None

        alt_cmd = launcher_posix.ProcessIdentity(
            pid=ident.pid,
            pgid=ident.pgid,
            start_ticks=ident.start_ticks,
            boot_id=ident.boot_id,
            pid_ns=ident.pid_ns,
            cmdline_marker="nonexistent-before-title-change|time.sleep(60)",
        )
        assert launcher_posix.verify_process_identity(alt_cmd) is True

        # Protected targets (pid 1, self) must never be signalled.
        self_ident = launcher_posix.capture_process_identity(os.getpid())
        assert self_ident is not None
        assert launcher_posix.terminate_verified_group(self_ident, grace_seconds=0.1) == "identity_mismatch"

        # Matching identity terminates cleanly.
        assert launcher_posix.terminate_verified_group(ident, grace_seconds=5.0) == "stopped"
        proc.wait(timeout=5)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


def test_process_tree_listens_on_port_distinguishes_owner(tmp_path: Path) -> None:
    ready = tmp_path / "port.txt"
    server_script = textwrap.dedent(
        """
        import socket, sys, time
        from pathlib import Path
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        s.listen(5)
        Path(sys.argv[1]).write_text(str(s.getsockname()[1]), encoding="utf-8")
        time.sleep(60)
        """
    )
    proc = launcher_posix.spawn_service_process(
        [sys.executable, "-c", server_script, str(ready)],
        env={"PATH": "/usr/bin:/bin"},
        cwd=tmp_path,
        log_path=tmp_path / "srv.log",
    )
    other_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    other_sock.bind(("127.0.0.1", 0))
    other_sock.listen(1)
    other_port = other_sock.getsockname()[1]
    try:
        deadline = time.monotonic() + 10.0
        while not ready.exists():
            assert proc.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        bound_port = int(ready.read_text(encoding="utf-8").strip())
        ident = launcher_posix.capture_process_identity(proc.pid)
        assert ident is not None
        assert launcher_posix.process_tree_listens_on_port(ident, bound_port) is True
        assert launcher_posix.process_tree_listens_on_port(ident, other_port) is False
    finally:
        other_sock.close()
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


def test_ensure_private_dir_and_mode_checks(tmp_path: Path) -> None:
    priv = tmp_path / "priv"
    launcher_posix.ensure_private_dir(priv)
    ok, _ = launcher_posix.check_private_dir_mode(priv)
    assert ok is True

    os.chmod(priv, 0o755)
    ok_bad, msg = launcher_posix.check_private_dir_mode(priv)
    assert ok_bad is False
    assert "0o700" in msg

    link = tmp_path / "link_dir"
    link.symlink_to(priv)
    with pytest.raises(PermissionError, match="symlink"):
        launcher_posix.ensure_private_dir(link)
