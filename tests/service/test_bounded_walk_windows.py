"""Tests verifying Windows process-tree reaping and lstat fallback in bounded_walk."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from topdown_agent.platform_layer import process_ops
from topdown_agent.service import bounded_walk as bw


async def test_kill_child_helpers_reap_windows_process_tree(monkeypatch) -> None:
    """On Windows, kill_child_sync/async reap descendant processes before killing the stub."""
    calls: list[tuple[str, int, bool, float]] = []
    killed: list[str] = []

    def _fake_tree(pid: int, *, force: bool = False, wait_timeout: float = 0.0) -> None:
        calls.append(("tree", pid, force, wait_timeout))

    proc = SimpleNamespace(pid=4321, kill=lambda: killed.append("stub"))
    monkeypatch.setattr(process_ops, "IS_WINDOWS", True)
    monkeypatch.setattr(process_ops, "kill_process_tree_windows", _fake_tree)

    process_ops.kill_child_sync(proc)
    await process_ops.kill_child_async(proc)
    assert calls == [("tree", 4321, True, 3.0), ("tree", 4321, True, 3.0)]
    assert killed == ["stub", "stub"]

    calls.clear()
    killed.clear()
    monkeypatch.setattr(process_ops, "IS_WINDOWS", False)
    process_ops.kill_child_sync(proc)
    await process_ops.kill_child_async(proc)
    assert calls == []
    assert killed == ["stub", "stub"]


async def test_kill_child_async_still_kills_proc_on_double_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    """If cancelling interrupts awaiting kill_process_tree_windows, finally still kills proc."""
    killed: list[int] = []
    proc = SimpleNamespace(pid=9999, kill=lambda: killed.append(9999))

    async def _cancelled_to_thread(*args, **kwargs) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(process_ops, "IS_WINDOWS", True)
    monkeypatch.setattr(process_ops.asyncio, "to_thread", _cancelled_to_thread)

    with pytest.raises(asyncio.CancelledError):
        await process_ops.kill_child_async(proc)
    assert killed == [9999]


def test_kill_process_tree_windows_waits_when_timeout_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    """kill_process_tree_windows passes bottom-up target list to psutil.wait_procs."""
    events: list[str] = []
    waited: list[tuple[list[object], float]] = []

    class _FakeProc:
        def __init__(self, pid: int, kids=()) -> None:
            self.pid = pid
            self._kids = list(kids)

        def children(self, recursive: bool = True):
            return self._kids

        def terminate(self) -> None:
            events.append(f"term:{self.pid}")

        def kill(self) -> None:
            events.append(f"kill:{self.pid}")

    child = _FakeProc(20)
    parent = _FakeProc(10, kids=[child])
    monkeypatch.setattr(psutil, "Process", lambda pid: parent)
    monkeypatch.setattr(psutil, "wait_procs", lambda targets, timeout=0: waited.append((list(targets), timeout)))

    process_ops.kill_process_tree_windows(10, force=True, wait_timeout=1.5)
    assert events == ["kill:20", "kill:10"]
    assert waited == [([child, parent], 1.5)]


def test_metadata_paths_windows_uses_lstat_for_vanished_entries(tmp_path: Path, monkeypatch) -> None:
    """When os.name == 'nt', _metadata_paths checks os.lstat so unlinked entries vanish accurately."""
    root = tmp_path / "tree"
    root.mkdir()
    vanished = root / "temp.txt"
    vanished.write_text("temp", encoding="utf-8")
    kept = root / "keep.txt"
    kept.write_text("kept", encoding="utf-8")

    real_os = bw.os
    scandir_orig = real_os.scandir

    class _Entries:
        def __init__(self, path: str | Path) -> None:
            self._it = scandir_orig(path)

        def __iter__(self):
            return self

        def __next__(self):
            entry = next(self._it)
            if Path(entry.path) == vanished:
                # Cache stat before unlinking so entry.stat() would be stale on Windows.
                entry.stat(follow_symlinks=False)
                vanished.unlink()
            return entry

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            self._it.close()

    fake_os = SimpleNamespace(**{**vars(real_os), "name": "nt", "scandir": _Entries})
    monkeypatch.setattr(bw, "os", fake_os)
    scan = bw.TreeScan(root)
    results = list(bw._metadata_paths(scan, {"since": 0.0, "size": None, "prune_dot": True}))
    assert results == [str(kept)]
    assert scan.report()["vanished"] == 1
