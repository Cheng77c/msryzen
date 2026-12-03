"""Directory inventories distinguish removed entries from unreadable entries."""
import errno
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from topdown_agent.service import bounded_walk as bw


def _collect(scan, mode, onerror=None):
    if mode == "walk":
        return list(scan.walk(onerror=onerror))
    if mode == "paths":
        return list(scan.paths())
    return list(bw._metadata_paths(scan, {"since": 0}))


@pytest.mark.parametrize("mode", ["walk", "paths", "metadata"])
@pytest.mark.parametrize("change", ["delete", "rename"])
@pytest.mark.parametrize("stage", ["stat", "open"])
def test_listed_directory_disappears(tmp_path, monkeypatch, mode, change, stage):
    root = tmp_path / "tree"
    root.mkdir()
    directory = root / "temporary"
    directory.mkdir()
    (root / "keep.txt").write_text("kept")
    scandir = bw.os.scandir
    stat = bw.os.stat
    changed = []

    def disappear():
        if change == "delete":
            directory.rmdir()
        else:
            directory.rename(tmp_path / "moved")
        changed.append(directory)

    def open_directory(path):
        if stage == "open" and Path(path) == directory:
            disappear()
        return scandir(path)

    def read_metadata(path, *args, **kwargs):
        if stage == "stat" and path == directory and kwargs.get("follow_symlinks", True):
            disappear()
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(bw.os, "scandir", open_directory)
    monkeypatch.setattr(bw.os, "stat", read_metadata)
    errors = []
    scan = bw.TreeScan(root)
    found = _collect(scan, mode, errors.append)
    assert changed == [directory], "the scan must reach the listed directory"
    assert found
    assert errors == [], "onerror is for unreadable entries"
    assert scan.report()["stop_reason"] == "complete"
    assert scan.report()["unreadable"] == 0
    assert scan.report()["vanished"] == 1
    assert scan.report()["pruned"] == 0


@pytest.mark.parametrize("mode", ["walk", "paths", "metadata"])
def test_isolated_inventory_transfers_vanished_report(tmp_path, monkeypatch, mode):
    root = tmp_path / "tree"
    root.mkdir()
    directory = root / "temporary"
    directory.mkdir()
    (root / "keep.txt").write_text("kept")
    worker = tmp_path / "inventory_worker.py"
    worker.write_text(f'''
import os, pathlib, runpy
original = os.scandir
def open_directory(path):
    if pathlib.Path(path) == pathlib.Path({str(directory)!r}):
        pathlib.Path(path).rmdir()
    return original(path)
os.scandir = open_directory
runpy.run_path({bw.__file__!r}, run_name="__main__")
''')
    processes = []

    def start():
        process = subprocess.Popen([sys.executable, "-I", "-S", "-B", str(worker)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        processes.append(process)
        return process

    monkeypatch.setattr(bw, "_start_inventory", start)
    reports = []
    errors = []
    found = list(bw._inventory(root, mode=mode, since=0, isolated=True,
                             on_report=reports.append, onerror=errors.append))
    assert found
    assert errors == []
    assert reports[-1]["stop_reason"] == "complete"
    assert reports[-1]["unreadable"] == 0
    assert reports[-1]["vanished"] == 1
    assert not directory.exists()
    assert len(processes) == 1 and processes[0].poll() is not None


@pytest.mark.parametrize("change", ["delete", "rename"])
def test_metadata_file_disappears_after_listing(tmp_path, monkeypatch, change):
    root = tmp_path / "tree"
    root.mkdir()
    temporary = root / "temporary.txt"
    temporary.write_text("temporary")
    kept = root / "keep.txt"
    kept.write_text("kept")
    scandir = bw.os.scandir
    changed = []

    class Entries:
        def __init__(self, path):
            self.entries = scandir(path)

        def __iter__(self):
            return self

        def __next__(self):
            entry = next(self.entries)
            if Path(entry.path) == temporary:
                if change == "delete":
                    temporary.unlink()
                else:
                    temporary.rename(tmp_path / "moved.txt")
                changed.append(temporary)
            return entry

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.entries.close()

    monkeypatch.setattr(bw.os, "scandir", Entries)
    scan = bw.TreeScan(root)
    assert _collect(scan, "metadata") == [str(kept)]
    assert changed == [temporary]
    assert scan.report()["stop_reason"] == "complete"
    assert scan.report()["unreadable"] == 0
    assert scan.report()["vanished"] == 1


@pytest.mark.parametrize("mode", ["walk", "paths", "metadata"])
def test_link_disappears_during_path_resolution(tmp_path, monkeypatch, mode):
    root = tmp_path / "tree"
    root.mkdir()
    target = tmp_path / "target.txt"
    target.write_text("kept")
    link = root / "temporary-link"
    link.symlink_to(target)
    readlink = bw.os.readlink
    changed = []

    def read_target(path, *args, **kwargs):
        if Path(path) == link:
            link.unlink()
            changed.append(link)
        return readlink(path, *args, **kwargs)

    # TreeScan's initial realpath does not traverse child entries.
    scan = bw.TreeScan(root)
    monkeypatch.setattr(bw.os, "readlink", read_target)
    errors = []
    assert _collect(scan, mode, errors.append) == ([] if mode != "walk" else [(str(root), [], [])])
    assert changed == [link]
    assert errors == []
    assert scan.report()["stop_reason"] == "complete"
    assert scan.report()["unreadable"] == 0
    assert scan.report()["vanished"] == 1
    assert scan.report()["pruned"] == 0
    assert target.read_text() == "kept"


@pytest.mark.parametrize("mode", ["walk", "paths", "metadata"])
@pytest.mark.parametrize("error", [errno.EACCES, errno.EIO, errno.ENOTDIR])
def test_other_directory_errors_still_make_inventory_incomplete(tmp_path, monkeypatch, mode, error):
    directory = tmp_path / "unreadable"
    directory.mkdir()
    scandir = bw.os.scandir

    def open_directory(path):
        if Path(path) == directory:
            raise OSError(error, "directory cannot be read", str(path))
        return scandir(path)

    monkeypatch.setattr(bw.os, "scandir", open_directory)
    scan = bw.TreeScan(tmp_path, strict=False)
    _collect(scan, mode)
    assert scan.report()["stop_reason"] == "unreadable"
    assert scan.report()["unreadable"] == 1
    assert scan.report().get("vanished", 0) == 0


@pytest.mark.parametrize("mode", ["walk", "paths", "metadata"])
def test_missing_required_root_is_still_incomplete(tmp_path, mode):
    scan = bw.TreeScan(tmp_path / "missing", strict=False)
    _collect(scan, mode)
    assert scan.report()["stop_reason"] == "unreadable"
    assert scan.report()["unreadable"] == 1


@pytest.mark.parametrize("error", [errno.ENOENT, errno.EACCES])
def test_search_handles_metadata_error_after_match(tmp_path, monkeypatch, error):
    path = tmp_path / "matched.txt"
    path.write_text("temporary")
    paths = bw.TreeScan.paths

    def disappear(scan, *args, **kwargs):
        for match in paths(scan, *args, **kwargs):
            if error == errno.ENOENT:
                match.unlink()
            yield match

    lstat = Path.lstat

    def metadata(candidate, *args, **kwargs):
        if candidate == path and error == errno.EACCES:
            raise PermissionError(errno.EACCES, "metadata cannot be read", str(candidate))
        return lstat(candidate, *args, **kwargs)

    monkeypatch.setattr(bw.TreeScan, "paths", disappear)
    monkeypatch.setattr(Path, "lstat", metadata)
    monkeypatch.setattr(bw.sys, "stdin", io.StringIO(json.dumps({
        "root": str(tmp_path), "pattern": "*", "limits": bw.asdict(bw.WalkLimits()),
        "deny_roots": [],
    }) + "\n"))
    wire = io.StringIO()
    monkeypatch.setattr(bw.sys, "stdout", wire)
    bw.main()
    result = json.loads(wire.getvalue().splitlines()[-1])
    assert result["matches"] == []
    assert result["stop_reason"] == ("complete" if error == errno.ENOENT else "unreadable")
    assert result["unreadable"] == (0 if error == errno.ENOENT else 1)
    assert result.get("vanished", 0) == (1 if error == errno.ENOENT else 0)
