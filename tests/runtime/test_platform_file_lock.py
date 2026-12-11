"""platform_layer.file_lock between real processes (design §8 boundary ③).

The holder is a separate Python process, so what is tested is the OS lock
(flock / LockFileEx), not the in-process threading.Lock layered on top of it.
Each test first proves its precondition — the child really holds the lock —
before judging the outcome.
"""
from __future__ import annotations

import errno
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

from topdown_agent.platform_layer import file_lock
from topdown_agent.platform_layer.file_lock import LockTimeout, exclusive

_HOLDER = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    from topdown_agent.platform_layer.file_lock import exclusive
    lock, ready = sys.argv[1], Path(sys.argv[2])
    with exclusive(lock, timeout=30):
        ready.write_text("held", encoding="utf-8")
        time.sleep(600)
""")


def _spawn_holder(lock: Path, tmp_path: Path) -> subprocess.Popen:
    ready = tmp_path / "ready"
    proc = subprocess.Popen([sys.executable, "-c", _HOLDER, str(lock), str(ready)],
                            cwd=str(Path(__file__).resolve().parents[2]))
    deadline = time.monotonic() + 60
    while not ready.exists():
        if proc.poll() is not None:
            raise AssertionError(f"holder exited early with {proc.returncode}")
        if time.monotonic() > deadline:
            proc.kill()
            raise AssertionError("holder never took the lock")
        time.sleep(0.05)
    return proc


def test_a_second_process_waits_then_times_out(tmp_path: Path) -> None:
    lock = tmp_path / "f.lock"
    holder = _spawn_holder(lock, tmp_path)
    try:
        t0 = time.monotonic()
        with pytest.raises(LockTimeout):
            with exclusive(lock, timeout=0.5):
                pytest.fail("entered a lock another process holds")
        assert time.monotonic() - t0 >= 0.45
    finally:
        holder.kill()
        holder.wait(30)


def test_killing_the_holder_releases_the_lock(tmp_path: Path) -> None:
    lock = tmp_path / "f.lock"
    holder = _spawn_holder(lock, tmp_path)
    try:
        with pytest.raises(LockTimeout):  # precondition: it is really held
            with exclusive(lock, timeout=0.3):
                pass
    finally:
        holder.kill()
        holder.wait(30)
    entered = False
    with exclusive(lock, timeout=10):
        entered = True
    assert entered


def test_threads_of_one_process_exclude_each_other(tmp_path: Path) -> None:
    lock = tmp_path / "f.lock"
    counter = tmp_path / "n"
    counter.write_text("0", encoding="utf-8")

    def bump() -> None:
        for _ in range(25):
            with exclusive(lock, timeout=30):
                n = int(counter.read_text(encoding="utf-8"))
                time.sleep(0.001)
                counter.write_text(str(n + 1), encoding="utf-8")

    threads = [threading.Thread(target=bump) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert counter.read_text(encoding="utf-8") == "100"


def test_a_timeout_is_not_an_oserror() -> None:
    # Callers that degrade on I/O trouble must not also swallow a held lock.
    assert not issubclass(LockTimeout, OSError)


def test_memory_lock_failure_is_logged_and_raised(
    tmp_path: Path, monkeypatch, caplog,
) -> None:
    from topdown_agent.runtime.memory import memory_lock as ml

    target = tmp_path / "note.md"
    (tmp_path / ".locks").mkdir()
    holder = _spawn_holder(tmp_path / ".locks" / "note.md.lock", tmp_path)
    monkeypatch.setattr(file_lock, "DEFAULT_TIMEOUT_S", 0.3)
    try:
        with caplog.at_level(logging.ERROR, logger=ml.__name__):
            with pytest.raises(LockTimeout):
                with ml.memory_lock(target):
                    pytest.fail("entered a memory lock another process holds")
    finally:
        holder.kill()
        holder.wait(30)
    assert any("memory lock not acquired" in r.getMessage() for r in caplog.records)


def test_memory_store_raises_on_held_lock_instead_of_dropping_the_write(
    tmp_path: Path, monkeypatch,
) -> None:
    """Held lock on a workspace memory file raises LockTimeout rather than dropping the write."""
    from topdown_agent.runtime.memory import store

    ws = tmp_path / "ws"
    locks = ws / ".msryzen" / "memory" / ".locks"
    locks.mkdir(parents=True)
    target = ws / ".msryzen" / "memory" / "thing.md"
    holder = _spawn_holder(locks / "thing.md.lock", tmp_path)
    monkeypatch.setattr(file_lock, "DEFAULT_TIMEOUT_S", 0.3)
    try:
        with pytest.raises(LockTimeout):
            store.create("workspace", "thing.md", "Lock test", "body", workspace_root=str(ws))
    finally:
        holder.kill()
        holder.wait(30)
    assert not target.exists()


def test_lock_fd_nonblocking_returns_false_when_held_and_true_after_release(
    tmp_path: Path,
) -> None:
    lock = tmp_path / "fd.lock"
    holder = _spawn_holder(lock, tmp_path)
    try:
        with open(lock, "a+b") as fh:
            assert file_lock.lock_fd(fh.fileno(), blocking=False) is False
    finally:
        holder.kill()
        holder.wait(30)
    with open(lock, "a+b") as fh:
        assert file_lock.lock_fd(fh.fileno(), blocking=False) is True
        file_lock.unlock_fd(fh.fileno())


def test_lock_handle_blocking_and_nonblocking_posix(tmp_path: Path) -> None:
    lock = tmp_path / "handle.lock"
    holder = _spawn_holder(lock, tmp_path)
    try:
        with open(lock, "a+b") as fh:
            assert file_lock.lock_handle(fh, blocking=False) is False
    finally:
        holder.kill()
        holder.wait(30)
    with open(lock, "a+b") as fh:
        assert file_lock.lock_handle(fh, blocking=True) is True
        file_lock.unlock_handle(fh)


def test_lock_handle_windows_msvcrt_branch(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[int, int, int]] = []
    block_state = {"deny": False}

    def fake_locking(fd: int, mode: int, nbytes: int) -> None:
        calls.append((fd, mode, nbytes))
        if block_state["deny"] and mode == 2:
            raise OSError(errno.EACCES, "locked")

    fake_msvcrt = types.SimpleNamespace(
        LK_LOCK=1, LK_NBLCK=2, LK_UNLCK=3, locking=fake_locking,
    )
    monkeypatch.setattr(file_lock, "IS_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)

    class _NoPreReadWrapper:
        def __init__(self, inner) -> None:
            self._inner = inner

        def fileno(self) -> int:
            return self._inner.fileno()

        def seek(self, *args):
            return self._inner.seek(*args)

        def read(self, *_args):
            raise PermissionError(errno.EACCES, "mandatory lock violation on read")

        def write(self, *_args):
            raise PermissionError(errno.EACCES, "mandatory lock violation on write")

    lock = tmp_path / "win.lock"
    with open(lock, "a+b") as raw_fh:
        fh = _NoPreReadWrapper(raw_fh)
        assert file_lock.lock_handle(fh, blocking=True) is True
        file_lock.unlock_handle(fh)
        block_state["deny"] = True
        assert file_lock.lock_handle(fh, blocking=False) is False
    assert [(mode, nbytes) for _fd, mode, nbytes in calls] == [(1, 1), (3, 1), (2, 1)]


def test_lock_fd_windows_preserves_offset(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(file_lock, "IS_WINDOWS", True)
    fake_msvcrt = types.SimpleNamespace(
        LK_LOCK=1, LK_NBLCK=2, LK_UNLCK=3, locking=lambda *_args: None,
    )
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    target = tmp_path / "offset.bin"
    fd = os.open(target, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.write(fd, b"abcd")
        assert os.lseek(fd, 0, os.SEEK_CUR) == 4
        assert file_lock.lock_fd(fd, blocking=True) is True
        assert os.lseek(fd, 0, os.SEEK_CUR) == 4
        file_lock.unlock_fd(fd)
        assert os.lseek(fd, 0, os.SEEK_CUR) == 4
    finally:
        os.close(fd)


def test_locked_directory_excludes_other_process_and_closes_fd(tmp_path: Path) -> None:
    target_dir = tmp_path / "locked_dir"
    target_dir.mkdir()
    holder_code = textwrap.dedent("""
        import sys, time
        from pathlib import Path
        from topdown_agent.platform_layer import file_lock
        ready = Path(sys.argv[2])
        with file_lock.locked_directory(sys.argv[1]):
            ready.write_text("held", encoding="utf-8")
            time.sleep(600)
    """)
    ready = tmp_path / "dir_ready"
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(target_dir), str(ready)],
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    deadline = time.monotonic() + 30
    while not ready.exists():
        assert proc.poll() is None
        assert time.monotonic() < deadline
        time.sleep(0.05)
    try:
        fd = os.open(target_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            assert file_lock.lock_fd(fd, blocking=False) is False
        finally:
            os.close(fd)
    finally:
        proc.kill()
        proc.wait(30)

    with file_lock.locked_directory(target_dir, nofollow=True) as dir_fd:
        assert isinstance(dir_fd, int)
        assert os.fstat(dir_fd).st_ino == target_dir.stat().st_ino
    with pytest.raises(OSError):
        os.fstat(dir_fd)


def test_locked_directory_windows_yields_none(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(file_lock, "IS_WINDOWS", True)
    fake_msvcrt = types.SimpleNamespace(
        LK_LOCK=1, LK_NBLCK=2, LK_UNLCK=3, locking=lambda *_args: None,
    )
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    target_dir = tmp_path / "win_dir"
    target_dir.mkdir()
    with file_lock.locked_directory(target_dir) as dir_fd:
        assert dir_fd is None
    assert (tmp_path / ".win_dir.lock").exists()
    assert not (target_dir / ".dir.lock").exists()
    assert list(target_dir.iterdir()) == []


def test_locked_directory_windows_refuses_symlinks_and_non_dirs(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr(file_lock, "IS_WINDOWS", True)
    fake_msvcrt = types.SimpleNamespace(
        LK_LOCK=1, LK_NBLCK=2, LK_UNLCK=3, locking=lambda *_args: None,
    )
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)

    outside = tmp_path / "outside"
    outside.mkdir()
    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(outside)
    with pytest.raises(OSError) as exc_info, file_lock.locked_directory(dir_link, nofollow=True):
        pass
    assert exc_info.value.errno == errno.ELOOP
    assert not (outside / ".dir.lock").exists()
    assert not (tmp_path / ".dir_link.lock").exists()
    assert not (tmp_path / ".outside.lock").exists()

    good_dir = tmp_path / "good_dir"
    good_dir.mkdir()
    outside_file = tmp_path / "outside_file"
    outside_file.write_text("x", encoding="utf-8")
    (tmp_path / ".good_dir.lock").symlink_to(outside_file)
    with pytest.raises(OSError) as lock_exc, file_lock.locked_directory(good_dir, nofollow=False):
        pass
    assert lock_exc.value.errno == errno.ELOOP

    regular_file = tmp_path / "plain.txt"
    regular_file.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError), file_lock.locked_directory(regular_file):
        pass


def test_locked_directory_windows_edge_cases(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(file_lock, "IS_WINDOWS", True)
    fake_msvcrt = types.SimpleNamespace(
        LK_LOCK=1, LK_NBLCK=2, LK_UNLCK=3, locking=lambda *_args: None,
    )
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)

    # Filesystem root cannot host a sibling lock file: fail closed with EINVAL.
    fs_root = Path(tmp_path.anchor)
    with pytest.raises(OSError) as root_exc, file_lock.locked_directory(fs_root):
        pass
    assert root_exc.value.errno == errno.EINVAL

    # nofollow=False follows a directory symlink to share the canonical target's sibling lock.
    real_dir = tmp_path / "real_target"
    real_dir.mkdir()
    link_dir = tmp_path / "link_target"
    link_dir.symlink_to(real_dir)
    with file_lock.locked_directory(link_dir, nofollow=False) as dir_fd:
        assert dir_fd is None
    assert (tmp_path / ".real_target.lock").exists()
    assert not (tmp_path / ".link_target.lock").exists()
    assert list(real_dir.iterdir()) == []

    # Relative "." resolves to its absolute path so its sibling lock is placed in its parent.
    rel_dir = tmp_path / "rel_target"
    rel_dir.mkdir()
    monkeypatch.chdir(rel_dir)
    with file_lock.locked_directory(".", nofollow=True) as dir_fd:
        assert dir_fd is None
    assert (tmp_path / ".rel_target.lock").exists()
    assert list(rel_dir.iterdir()) == []

    # Unwritable parent fails closed with PermissionError without writing inside target_dir.
    ro_child = tmp_path / "ro_child"
    ro_child.mkdir()
    expected_lock = tmp_path / ".ro_child.lock"

    def _deny_open(lock_path: Path, *args, **kwargs):
        raise PermissionError(errno.EACCES, "parent directory is read-only", str(lock_path))

    monkeypatch.setattr(file_lock, "exclusive", _deny_open)
    with pytest.raises(PermissionError), file_lock.locked_directory(ro_child, nofollow=True):
        pass
    assert not expected_lock.exists()
    assert list(ro_child.iterdir()) == []
