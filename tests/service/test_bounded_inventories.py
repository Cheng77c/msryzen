"""A size/digest inventory must not silently certify a partial tree."""
import asyncio
import json
from pathlib import Path
import sys
import threading
import time

import psutil
import pytest

from topdown_agent.service import bounded_walk as bw, staging
from topdown_agent.workspace import layout


def test_size_inventory_honours_entry_budget(tmp_path, monkeypatch):
    for i in range(30):
        (tmp_path / str(i)).write_text("data")
    original = bw.WalkLimits
    monkeypatch.setattr(bw, "WalkLimits", lambda *a, **kw: original(max_entries=7, max_results=7))
    with pytest.raises(bw.TraversalIncomplete, match="entries"):
        staging.tree_bytes(tmp_path)


@pytest.mark.parametrize("kind", ["written", "size"])
def test_command_product_inventory_is_bounded_inside_a_wide_directory(tmp_path, kind):
    from topdown_agent.service import limits
    for i in range(50): (tmp_path / str(i)).write_text("data")
    paths = (limits.files_written_since(tmp_path, 0, max_entries=7) if kind == "written"
             else limits.files_cut_at_size_limit(tmp_path, 4, 0, max_entries=7))
    assert len(paths) <= 7, "entry limits apply within a directory as well as between directories"
    assert paths.report["stop_reason"] == "limit"
    assert paths.report["visited"] <= 7


@pytest.mark.parametrize("kind", ["wide", "zero", "deep", "loop"])
def test_actual_visit_and_depth_limits(tmp_path, kind):
    if kind in ("wide", "zero"):
        for i in range(60):
            (tmp_path / f"item-{i}.txt").write_text("data")
    elif kind == "deep":
        path = tmp_path
        for i in range(12):
            path = path / str(i)
            path.mkdir()
            (path / "item.txt").write_text("data")
    else:
        (tmp_path / "loop").symlink_to(tmp_path, target_is_directory=True)
        (tmp_path / "item.txt").write_text("data")
    scan = bw.TreeScan(tmp_path, limits=bw.WalkLimits(13, 3, 2, 5), strict=False)
    found = list(scan.paths("*.absent" if kind == "zero" else "*", files_only=True))
    assert scan.visited <= 13
    assert len(found) <= 5
    assert scan.stop_reason == ("complete" if kind == "loop" else "limit")
    if kind == "deep":
        assert scan.limit == "depth"
        assert all(len(p.relative_to(tmp_path).parts) <= 4 for p in found)
    if kind == "zero":
        assert not found and scan.limit == "entries"


def test_unreadable_directory_and_excluded_subtree_are_visible(tmp_path, monkeypatch):
    (tmp_path / "visible.txt").write_text("data")
    hidden = tmp_path / "private"; hidden.mkdir()
    excluded = tmp_path / "restricted"; excluded.mkdir()
    (excluded / "item.txt").write_text("data")
    original = bw.os.scandir
    opened = []

    def scan(path):
        opened.append(Path(path))
        if Path(path) == hidden:
            raise PermissionError("synthetic unreadable directory")
        return original(path)

    monkeypatch.setattr(bw.os, "scandir", scan)
    walk = bw.TreeScan(tmp_path, deny_roots=[excluded], strict=False)
    found = list(walk.paths(files_only=True))
    assert tmp_path / "visible.txt" in found
    assert excluded not in opened
    assert walk.stop_reason == "unreadable" and walk.unreadable == 2


def test_regular_storage_mount_is_distinct_from_a_pseudo_filesystem(tmp_path, monkeypatch):
    pseudo = tmp_path / "pseudo"; pseudo.mkdir()
    storage = pseudo / "storage"; storage.mkdir()
    (storage / "visible.txt").write_text("data")
    monkeypatch.setattr(bw, "_PSEUDO_ROOTS", (str(pseudo),))
    monkeypatch.setattr(bw, "_memory_filesystems", lambda: (str(storage),), raising=False)
    scan = bw.TreeScan(storage, strict=False)
    assert list(scan.paths(files_only=True)) == [storage / "visible.txt"]
    assert scan.stop_reason == "complete"
    assert bw.TreeScan(pseudo, strict=False)._denied(pseudo)
    assert bw.TreeScan(storage, deny_roots=[storage], strict=False)._denied(storage)


def test_cooperative_metadata_inventory_keeps_time_size_and_directory_filters(tmp_path):
    import os

    for name, content in (("current.txt", "data"), ("old.txt", "data"), ("large.txt", "longer")):
        (tmp_path / name).write_text(content)
    os.utime(tmp_path / "old.txt", (1, 1))
    for rel in (".hidden", layout.PRODUCT_RUNS_DIR):
        (tmp_path / rel).mkdir(parents=True)
        (tmp_path / rel / "ignored.txt").write_text("data")
    found = bw.file_inventory(tmp_path, 2, size=4, prune_dot=True)
    assert found == [str(tmp_path / "current.txt")]
    assert found.report["stop_reason"] == "complete"


async def test_one_tool_run_reuses_and_reaps_its_inventory_process(tmp_path, monkeypatch):
    from topdown_agent.service import runner
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.specs import ToolSpec

    started = []
    original = bw.subprocess.Popen
    def record(argv, **kwargs):
        process = original(argv, **kwargs)
        if str(Path(bw.__file__).resolve()) in argv:
            started.append(process)
        return process
    monkeypatch.setattr(bw.subprocess, "Popen", record)
    spec = ToolSpec(name="msconvert", default_binary=sys.executable, version="0",
        supported_input_extensions=(), param_defs={}, expected_output_patterns=(),
        build_command=lambda *args: [sys.executable, "-c", "print('done')"],
        hooks={"parse_progress": lambda *args: None, "validate_inputs": lambda *args: None})
    result = await runner.run_tool_process(spec, (), tmp_path / "out",
        {"binary_path": sys.executable}, ToolServiceConfig())
    assert result.status == "completed", result.error_message
    assert len(started) == 1, "one run should reuse one owned scanner across its inventories"
    assert all(p.poll() is not None for p in started), "the run must reap its inventory process"


def _slow_scandir(original, delay):
    class Slow:
        def __init__(self, path):
            self.entries = original(path)
        def __iter__(self): return self
        def __next__(self):
            time.sleep(delay)
            return next(self.entries)
        def close(self): self.entries.close()
        def __enter__(self): return self
        def __exit__(self, *args): self.close()
    return Slow


def test_cooperative_cancel_stops_the_scanning_thread(tmp_path, monkeypatch):
    for i in range(100): (tmp_path / str(i)).write_text("data")
    monkeypatch.setattr(bw.os, "scandir", _slow_scandir(bw.os.scandir, .01))
    event = threading.Event()
    scan = bw.TreeScan(tmp_path, cancel=event, strict=False)
    worker = threading.Thread(target=lambda: list(scan.paths()))
    worker.start()
    try:
        deadline = time.monotonic() + 2
        while scan.visited < 3 and time.monotonic() < deadline: time.sleep(.005)
        started = time.monotonic()
        event.set()
        worker.join(.2)
        assert not worker.is_alive(), "actual scanning thread must exit"
        assert time.monotonic() - started < .2
        assert scan.stop_reason == "cancelled"
        assert scan.visited < 10
    finally:
        event.set()
        worker.join(3)


def test_slow_directory_deadline_checks_inside_iteration(tmp_path, monkeypatch):
    for i in range(100): (tmp_path / str(i)).write_text("data")
    monkeypatch.setattr(bw.os, "scandir", _slow_scandir(bw.os.scandir, .01))
    scan = bw.TreeScan(tmp_path, limits=bw.WalkLimits(max_seconds=.07), strict=False)
    list(scan.paths())
    assert scan.stop_reason == "timeout"
    assert scan.visited <= 8


def _worker(tmp_path):
    # Delay is in the real scanning child, including a blocking filesystem call.
    script = tmp_path / "slow_worker.py"
    visits = tmp_path / "visits.txt"
    pid = tmp_path / "worker.pid"
    script.write_text(f'''
import importlib.util, os, pathlib, sys, time
spec = importlib.util.spec_from_file_location("scan_worker", {str(Path(bw.__file__))!r})
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
pathlib.Path({str(pid)!r}).write_text(str(os.getpid()))
original = m.os.scandir
class Slow:
    def __init__(self, path): self.entries = original(path)
    def __next__(self):
        time.sleep(.05)
        entry = next(self.entries)
        with open({str(visits)!r}, "a") as stream: stream.write(entry.name + "\\n")
        return entry
    def __iter__(self): return self
    def close(self): self.entries.close()
m.os.scandir = Slow
m.main()
''')
    return [sys.executable, str(script)], visits, pid


@pytest.mark.parametrize("stop", ["timeout", "cancelled"])
async def test_search_child_actually_exits_and_retains_partial_matches(tmp_path, monkeypatch, stop):
    root = tmp_path / "tree"; root.mkdir()
    for i in range(50): (root / f"item-{i}.txt").write_text("data")
    command, visits, pid = _worker(tmp_path)
    # Warm the worker to its input wait. The unchanged 0.6s budget measures
    # scanning, independently of scheduler delay during interpreter startup.
    process = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=4 * 1024 * 1024)
    deadline = time.monotonic() + 3
    while not pid.exists() and time.monotonic() < deadline: await asyncio.sleep(.01)
    assert pid.exists()
    async def prepared(*args, **kwargs): return process
    monkeypatch.setattr(bw.asyncio, "create_subprocess_exec", prepared)
    limits = bw.WalkLimits(max_seconds=.6 if stop == "timeout" else 10)
    task = asyncio.create_task(bw.search(root, "*", limits=limits, worker_command=command))
    deadline = time.monotonic() + 3
    while not visits.exists() and time.monotonic() < deadline: await asyncio.sleep(.01)
    assert visits.exists(), "test must reach the directory scan"
    if stop == "cancelled":
        await asyncio.sleep(.12)
        task.cancel()
    started = time.monotonic()
    result = await task
    assert time.monotonic() - started < 1
    assert result["stop_reason"] == stop and result["worker_exited"]
    assert result["matches"], result
    assert not psutil.pid_exists(int(pid.read_text())), "scan process must be reaped"
    before = visits.read_text()
    await asyncio.sleep(.1)
    assert visits.read_text() == before
    assert len(before.splitlines()) < 20


@pytest.mark.parametrize("stop", ["timeout", "cancelled"])
async def test_strict_inventory_joins_thread_and_scan_process(tmp_path, monkeypatch, stop):
    root = tmp_path / "tree"; root.mkdir()
    for i in range(50): (root / str(i)).write_text("data")
    command, visits, pid = _worker(tmp_path)
    popen = bw.subprocess.Popen
    process = popen(command, stdin=bw.subprocess.PIPE, stdout=bw.subprocess.PIPE, stderr=bw.subprocess.DEVNULL)
    deadline = time.monotonic() + 3
    while not pid.exists() and time.monotonic() < deadline: await asyncio.sleep(.01)
    assert pid.exists()
    monkeypatch.setattr(bw.subprocess, "Popen", lambda argv, **kw: process)
    done = threading.Event()
    def inventory():
        try:
            return list(bw.rglob(root, limits=bw.WalkLimits(max_seconds=.6 if stop == "timeout" else 10)))
        finally:
            done.set()
    task = asyncio.create_task(bw.to_thread(inventory))
    deadline = time.monotonic() + 3
    while not visits.exists() and time.monotonic() < deadline: await asyncio.sleep(.01)
    assert visits.exists()
    if stop == "cancelled": task.cancel()
    started = time.monotonic()
    with pytest.raises(asyncio.CancelledError if stop == "cancelled" else bw.TraversalIncomplete):
        await task
    assert time.monotonic() - started < 1
    assert done.is_set(), "caller cancellation must join actual inventory work"
    assert not psutil.pid_exists(int(pid.read_text()))
    assert not any(t.name == "directory-inventory-reader" for t in threading.enumerate())
    before = visits.read_text()
    await asyncio.sleep(.1)
    assert visits.read_text() == before
