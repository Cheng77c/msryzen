"""A failed thread-store flush must not stop later flushes (persistence_guard)."""
from __future__ import annotations

import errno
import os
import pickle
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import PersistentDict

from topdown_agent.runtime import persistence_guard


def test_a_failed_flush_is_logged_and_the_next_one_saves(tmp_path: Path, monkeypatch, caplog) -> None:
    assert persistence_guard.install()
    store = PersistentDict(filename=str(tmp_path / ".langgraph_ops.pckl"))
    store["thread-a"] = {"v": 1}

    real_dump = PersistentDict.dump
    def full_disk(self, fileobj):  # type: ignore[no-untyped-def]
        raise OSError(errno.EDQUOT, "Disk quota exceeded")
    monkeypatch.setattr(PersistentDict, "dump", full_disk)
    store.sync()                         # raised before the guard, ending the loop
    assert "Disk quota exceeded" in caplog.text

    monkeypatch.setattr(PersistentDict, "dump", real_dump)
    store["thread-b"] = {"v": 2}
    store.sync()
    saved = pickle.loads((tmp_path / ".langgraph_ops.pckl").read_bytes())
    assert set(saved) == {"thread-a", "thread-b"}


def test_a_failed_flush_removes_its_temp_file(tmp_path: Path, monkeypatch) -> None:
    """The temp inode created under a full quota kept failing after the quota
    was freed; sync() reuses the path, so the guard must remove it."""
    assert persistence_guard.install()
    store = PersistentDict(filename=str(tmp_path / "ops.pckl"))
    store["x"] = 1
    real_close = None

    class _FailingClose:
        def __init__(self, f):  # type: ignore[no-untyped-def]
            self._f = f
        def __getattr__(self, name):  # type: ignore[no-untyped-def]
            return getattr(self._f, name)
        def close(self):  # type: ignore[no-untyped-def]
            self._f.close()
            raise OSError(errno.EDQUOT, "Disk quota exceeded")

    import builtins
    real_open = builtins.open
    monkeypatch.setattr("langgraph.checkpoint.memory.open",
                        lambda *a, **k: _FailingClose(real_open(*a, **k)), raising=False)
    store.sync()
    assert not (tmp_path / "ops.pckl.tmp").exists()


def test_a_failed_final_flush_raises_and_keeps_the_data(tmp_path: Path, monkeypatch) -> None:
    """close() is sync() + clear(); swallowing its failure would drop unsaved
    threads with no later round to retry."""
    assert persistence_guard.install()
    store = PersistentDict(filename=str(tmp_path / "ops.pckl"))
    store["thread-a"] = {"v": 1}
    def full_disk(self, fileobj):  # type: ignore[no-untyped-def]
        raise OSError(errno.EDQUOT, "Disk quota exceeded")
    monkeypatch.setattr(PersistentDict, "dump", full_disk)
    with pytest.raises(OSError):
        store.close()
    assert store["thread-a"] == {"v": 1}


def test_install_is_idempotent() -> None:
    assert persistence_guard.install() and persistence_guard.install()
    assert getattr(PersistentDict.sync, "_td_guarded", False)


def test_the_real_cause_is_logged_when_windows_cannot_remove_the_open_temp_file(
        tmp_path: Path, monkeypatch, caplog) -> None:
    """On Windows the upstream error path removes its temp file while it is still
    open: WinError 32 is raised and the real error is only its __context__."""
    assert persistence_guard.install()
    store = PersistentDict(filename=str(tmp_path / "ops.pckl"))
    store["x"] = 1
    def full_disk(self, fileobj):  # type: ignore[no-untyped-def]
        raise OSError(errno.EDQUOT, "Disk quota exceeded")
    def file_in_use(path):  # type: ignore[no-untyped-def]
        raise PermissionError(32, "The process cannot access the file")
    monkeypatch.setattr(PersistentDict, "dump", full_disk)
    monkeypatch.setattr(os, "remove", file_in_use)
    store.sync()
    assert "The process cannot access the file" in caplog.text
    assert "Disk quota exceeded" in caplog.text
