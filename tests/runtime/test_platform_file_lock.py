"""platform_layer.file_lock between real processes (design §8 boundary ③).

The holder is a separate Python process, so what is tested is the OS lock
(flock / LockFileEx), not the in-process threading.Lock layered on top of it.
Each test first proves its precondition — the child really holds the lock —
before judging the outcome.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import textwrap
import threading
import time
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
