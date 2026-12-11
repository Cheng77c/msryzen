"""POSIX process, lock, signal, permission, and /proc helpers for the msryzen launcher."""
from __future__ import annotations

import contextlib
import getpass
import os
import signal
import stat
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from topdown_agent import platform_layer
from topdown_agent.platform_layer import IS_WINDOWS

_LOOPBACK_HEX_V4 = frozenset({"0100007F", "00000000"})
_LOOPBACK_HEX_V6 = frozenset({
    "00000000000000000000000001000000",
    "0000000000000000FFFF00000100007F",
    "00000000000000000000000000000000",
})


@dataclass(frozen=True)
class ProcessIdentity:
    """Recorded kernel identity of a supervised process to guard against PID reuse."""

    pid: int
    pgid: int
    start_ticks: int | None
    boot_id: str | None
    pid_ns: int | None
    cmdline_marker: str = ""


class InstanceLock:
    """Open OS file lock held for the lifetime of a launcher supervisor."""

    def __init__(self, path: Path, fd: int) -> None:
        self.path = path
        self._fd: int | None = fd

    def release(self) -> None:
        """Unlock and close the underlying descriptor (idempotent)."""
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        if not IS_WINDOWS:
            import fcntl

            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(fd)

    def __enter__(self) -> InstanceLock:
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()


def acquire_instance_lock(lock_path: Path) -> InstanceLock | None:
    """Acquire an exclusive non-blocking lock on ``lock_path``, or return None if held."""
    if IS_WINDOWS:
        raise NotImplementedError("acquire_instance_lock is POSIX-only")
    import fcntl

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except OSError:
        os.close(fd)
        raise
    return InstanceLock(lock_path, fd)


def is_instance_locked(lock_path: Path) -> bool:
    """Return True when another live process currently holds the flock on ``lock_path``."""
    if IS_WINDOWS or not lock_path.exists():
        return False
    lock = acquire_instance_lock(lock_path)
    if lock is None:
        return True
    lock.release()
    return False


def current_uid() -> int:
    """Return the current POSIX user ID (0 on non-POSIX platforms)."""
    if IS_WINDOWS:
        return 0
    return os.getuid()


def current_username() -> str:
    """Return the current OS user name without reading environment variables directly."""
    if not IS_WINDOWS:
        import pwd

        try:
            return pwd.getpwuid(os.getuid()).pw_name
        except KeyError:
            pass
    return getpass.getuser()


def _is_windows() -> bool:
    return IS_WINDOWS or platform_layer.IS_WINDOWS


def ensure_private_dir(path: Path) -> None:
    """Create ``path`` if missing, reject symlinks, and enforce mode 0700 or Windows ACL."""
    if _is_windows():
        from topdown_agent.platform_layer import securehome

        securehome.create_private_dir(path)
        return
    if path.is_symlink():
        raise PermissionError(f"refusing symlink for private directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    ok, reason = check_private_dir_mode(path)
    if not ok:
        raise PermissionError(f"private directory check failed for {path}: {reason}")


def check_private_dir_mode(path: Path) -> tuple[bool, str]:
    """Verify ``path`` is a real directory owned by the current user (0700 or Windows ACL)."""
    if _is_windows():
        from topdown_agent.platform_layer import securehome

        return securehome.verify_private_dir(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False, "directory does not exist"
    except OSError as exc:
        return False, str(exc)
    if stat.S_ISLNK(st.st_mode):
        return False, "path is a symlink"
    if not stat.S_ISDIR(st.st_mode):
        return False, "path is not a directory"
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o077:
        return False, f"mode {oct(mode)} grants group/other access (expected 0o700)"
    if not IS_WINDOWS and st.st_uid != os.getuid():
        return False, f"owned by uid {st.st_uid}, expected {os.getuid()}"
    return True, f"mode {oct(mode)}"


def current_boot_id() -> str | None:
    """Read the Linux kernel boot_id, or None when unavailable."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError:
        return None


def _pid_ns_of(pid: int | str) -> int | None:
    try:
        return os.stat(f"/proc/{pid}/ns/pid").st_ino
    except OSError:
        return None


def _read_proc_stat(pid: int) -> tuple[str, int, int, int, int] | None:
    """Return ``(state, ppid, pgrp, session, start_ticks)`` from ``/proc/<pid>/stat``."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return None
    parts = raw.rsplit(b")", 1)
    if len(parts) != 2:
        return None
    fields = parts[1].split()
    if len(fields) <= 19:
        return None
    try:
        return (
            fields[0].decode("ascii", errors="replace"),
            int(fields[1]),
            int(fields[2]),
            int(fields[3]),
            int(fields[19]),
        )
    except ValueError:
        return None


def _read_proc_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()


def _caller_ancestors() -> set[int]:
    ancestors: set[int] = set()
    cur = os.getpid()
    while cur > 1 and cur not in ancestors:
        ancestors.add(cur)
        info = _read_proc_stat(cur)
        if info is None or info[1] <= 1:
            break
        cur = info[1]
    return ancestors


def _is_protected_target(pid: int, pgid: int) -> bool:
    """Return True if ``pid`` or ``pgid`` must never be signalled by this process."""
    if pid <= 1 or pgid <= 1:
        return True
    if pid in _caller_ancestors():
        return True
    return not IS_WINDOWS and pgid in (os.getpgrp(), os.getsid(0))


def capture_process_identity(pid: int, *, cmdline_marker: str = "") -> ProcessIdentity | None:
    """Capture a live process's ``/proc`` identity, or return None if not alive."""
    info = _read_proc_stat(pid)
    if info is None or info[0] == "Z":
        return None
    _, _, pgrp, _, start_ticks = info
    return ProcessIdentity(
        pid=pid,
        pgid=pgrp,
        start_ticks=start_ticks,
        boot_id=current_boot_id(),
        pid_ns=_pid_ns_of(pid),
        cmdline_marker=cmdline_marker,
    )


def _cmdline_matches(cmdline: str, marker: str) -> bool:
    if not marker:
        return True
    parts = [part for part in marker.split("|") if part]
    return any(part in cmdline for part in parts)


def verify_process_identity(identity: ProcessIdentity) -> bool:
    """Return True only when ``identity.pid`` is live and matches boot, namespace, start time, and cmdline."""
    if identity.pid <= 1:
        return False
    if identity.boot_id is not None and identity.boot_id != current_boot_id():
        return False
    if identity.pid_ns is not None and identity.pid_ns != _pid_ns_of(identity.pid):
        return False
    info = _read_proc_stat(identity.pid)
    if info is None or info[0] == "Z":
        return False
    if identity.start_ticks is not None and info[4] != identity.start_ticks:
        return False
    return _cmdline_matches(_read_proc_cmdline(identity.pid), identity.cmdline_marker)


def _resolve_signal(sig_name: str) -> int:
    sig = getattr(signal, sig_name, None)
    if sig is None:
        raise ValueError(f"unsupported signal: {sig_name}")
    return int(sig)


def signal_verified_process(identity: ProcessIdentity, sig_name: str) -> bool:
    """Send ``sig_name`` to ``identity.pid`` only after verifying identity and safety guards."""
    if _is_protected_target(identity.pid, identity.pgid):
        return False
    if not verify_process_identity(identity):
        return False
    sig = _resolve_signal(sig_name)
    try:
        os.kill(identity.pid, sig)
    except ProcessLookupError:
        return False
    return True


def _send_group_or_pid(identity: ProcessIdentity, sig: int) -> bool:
    info = _read_proc_stat(identity.pid)
    if info is None or info[0] == "Z":
        return False
    actual_pgrp = info[2]
    try:
        if actual_pgrp == identity.pgid and actual_pgrp == identity.pid:
            os.killpg(actual_pgrp, sig)
        else:
            os.kill(identity.pid, sig)
    except ProcessLookupError:
        return False
    return True


def _wait_until_gone(
    identity: ProcessIdentity,
    timeout: float,
    *,
    poll_interval: float,
    clock: Callable[[], float],
    sleep_fn: Callable[[float], None],
) -> bool:
    deadline = clock() + max(timeout, 0.0)
    while clock() < deadline:
        if not verify_process_identity(identity):
            return True
        sleep_fn(min(poll_interval, max(0.0, deadline - clock())))
    return not verify_process_identity(identity)


def terminate_verified_group(
    identity: ProcessIdentity,
    *,
    grace_seconds: float = 10.0,
    poll_interval: float = 0.1,
    clock: Callable[[], float] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> str:
    """Gracefully stop a verified process group with SIGTERM, escalating to SIGKILL after grace.

    Returns one of ``"already_stopped"``, ``"identity_mismatch"``, ``"stopped"``, ``"killed"``.
    """
    now = clock or time.monotonic
    wait = sleep_fn or time.sleep
    if _is_protected_target(identity.pid, identity.pgid):
        return "identity_mismatch"
    if not verify_process_identity(identity):
        return "already_stopped"
    if not _send_group_or_pid(identity, int(signal.SIGTERM)):
        return "already_stopped"
    if _wait_until_gone(identity, grace_seconds, poll_interval=poll_interval, clock=now, sleep_fn=wait):
        return "stopped"
    if not verify_process_identity(identity):
        return "stopped"
    _send_group_or_pid(identity, int(signal.SIGKILL))
    _wait_until_gone(identity, 2.0, poll_interval=poll_interval, clock=now, sleep_fn=wait)
    return "killed"


def _parse_tcp_table_inodes(table_path: Path, allowed_ips: frozenset[str], port: int) -> set[str]:
    inodes: set[str] = set()
    try:
        lines = table_path.read_text(encoding="ascii").splitlines()[1:]
    except OSError:
        return inodes
    for line in lines:
        cols = line.split()
        if len(cols) < 10 or cols[3] != "0A":
            continue
        ip_hex, _, port_hex = cols[1].partition(":")
        if ip_hex.upper() in allowed_ips and int(port_hex, 16) == port:
            inodes.add(f"socket:[{cols[9]}]")
    return inodes


def _listening_socket_inodes(port: int) -> set[str]:
    return (
        _parse_tcp_table_inodes(Path("/proc/net/tcp"), _LOOPBACK_HEX_V4, port)
        | _parse_tcp_table_inodes(Path("/proc/net/tcp6"), _LOOPBACK_HEX_V6, port)
    )


def _group_member_pids(identity: ProcessIdentity) -> set[int]:
    pids: set[int] = {identity.pid}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return pids
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        info = _read_proc_stat(pid)
        if info is not None and info[0] != "Z" and info[2] == identity.pgid:
            pids.add(pid)
    return pids


def _pid_holds_inode(pid: int, wanted: set[str]) -> bool:
    fd_dir = Path(f"/proc/{pid}/fd")
    try:
        fd_names = os.listdir(fd_dir)
    except OSError:
        return False
    for fd_name in fd_names:
        with contextlib.suppress(OSError):
            if os.readlink(fd_dir / fd_name) in wanted:
                return True
    return False


def process_tree_listens_on_port(identity: ProcessIdentity, port: int) -> bool:
    """Return True if any live process in ``identity``'s process group holds a listening socket on ``port``."""
    if not verify_process_identity(identity):
        return False
    wanted = _listening_socket_inodes(port)
    if not wanted:
        return False
    return any(_pid_holds_inode(pid, wanted) for pid in _group_member_pids(identity))


def spawn_service_process(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    log_path: Path,
) -> subprocess.Popen[bytes]:
    """Start a supervised service in its own session with an explicit clean environment."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log_file:
        return subprocess.Popen(
            list(argv),
            cwd=str(cwd),
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )


def spawn_detached(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    log_path: Path,
) -> int:
    """Start a detached daemon process in a new session so it survives terminal close."""
    proc = spawn_service_process(argv, env=env, cwd=cwd, log_path=log_path)
    return proc.pid


def spawn_detached_quiet(argv: Sequence[str]) -> bool:
    """Launch a detached helper command (such as ``xdg-open``) with stdio redirected to devnull."""
    try:
        subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    except OSError:
        return False
    return True


def install_termination_handlers(
    on_terminate: Callable[[int], None],
    *,
    ignore_sighup: bool = True,
) -> None:
    """Register SIGTERM/SIGINT handlers (and ignore SIGHUP) for the daemonized supervisor."""
    def _handler(signum: int, _frame: object) -> None:
        on_terminate(signum)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
    sighup = getattr(signal, "SIGHUP", None)
    if ignore_sighup and sighup is not None:
        signal.signal(sighup, signal.SIG_IGN)
