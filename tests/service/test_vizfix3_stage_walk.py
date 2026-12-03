import errno
import os
from pathlib import Path

import pytest

from topdown_agent.service import viewer_stage as vs


class _OrderedEntries:
    def __init__(self, entries):
        self.entries = iter(entries)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.entries)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass


@pytest.mark.parametrize("remaining", ["ordinary", "outside_link"])
def test_session_walk_handles_disappearing_directory_and_checks_remaining(tmp_path, monkeypatch, remaining):
    root = tmp_path / "workspace"
    vanished = root / "a-vanished"
    kept = root / "z-kept"
    vanished.mkdir(parents=True)
    kept.mkdir()
    preserved = kept / "a-preserved.txt"
    preserved.write_text("content", encoding="utf-8")
    if remaining == "outside_link":
        outside = tmp_path / "outside.txt"
        outside.write_text("outside", encoding="utf-8")
        try:
            (kept / "z-outside.txt").symlink_to(outside)
        except OSError as exc:
            if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                pytest.skip("symlinks require an unavailable Windows privilege")
            raise

    scope = vs.SessionScope("t1", str(root))
    scandir = os.scandir
    walk = os.walk
    bounds = vs.path_bounds.is_within
    errors = []
    checked = []

    def scan_after_disappearance(path):
        if Path(path) == vanished:
            vanished.rmdir()
        if Path(path) in (root, kept):
            with scandir(path) as entries:
                return _OrderedEntries(sorted(entries, key=lambda entry: entry.name))
        return scandir(path)

    def trace_walk(top, topdown=True, onerror=None, followlinks=False):
        def trace_error(exc):
            errors.append(exc)
            onerror(exc)
        return walk(top, topdown=topdown, onerror=trace_error, followlinks=followlinks)

    def trace_bounds(root_path, child):
        checked.append(Path(child))
        return bounds(root_path, child)

    monkeypatch.setattr(vs.os, "scandir", scan_after_disappearance)
    monkeypatch.setattr(vs.os, "walk", trace_walk)
    monkeypatch.setattr(vs.path_bounds, "is_within", trace_bounds)
    if remaining == "ordinary":
        assert scope.check(root, tree=True) == root
    else:
        with pytest.raises(PermissionError, match="Directory contains an out-of-session path"):
            scope.check(root, tree=True)
        assert kept / "z-outside.txt" in checked
    assert len(errors) == 1
    assert isinstance(errors[0], FileNotFoundError)
    assert Path(errors[0].filename) == vanished
    assert not vanished.exists()
    assert preserved in checked


class MissingEntryError(OSError):
    pass


@pytest.mark.parametrize(
    "error", [FileNotFoundError("missing entry"), MissingEntryError(errno.ENOENT, "missing entry")],
    ids=["file-not-found", "other-enoent-subclass"],
)
def test_session_walk_ignores_only_missing_entry_errors(tmp_path, monkeypatch, error):
    root = tmp_path / "workspace"
    missing = root / "missing"
    kept = root / "kept"
    missing.mkdir(parents=True)
    kept.mkdir()
    preserved = kept / "preserved.txt"
    preserved.write_text("content", encoding="utf-8")
    scope = vs.SessionScope("t1", str(root))
    scandir = os.scandir
    bounds = vs.path_bounds.is_within
    checked = []

    def scan_with_missing_entry(path):
        if Path(path) == missing:
            raise error
        return scandir(path)

    def trace_bounds(root_path, child):
        checked.append(Path(child))
        return bounds(root_path, child)

    monkeypatch.setattr(vs.os, "scandir", scan_with_missing_entry)
    monkeypatch.setattr(vs.path_bounds, "is_within", trace_bounds)
    assert scope.check(root, tree=True) == root
    assert preserved in checked


@pytest.mark.parametrize(
    "error", [PermissionError(errno.EACCES, "directory unavailable"),
              NotADirectoryError(errno.ENOTDIR, "directory unavailable"),
              OSError(errno.EIO, "directory unavailable")],
    ids=["permission", "not-directory", "io-error"],
)
def test_session_walk_propagates_other_os_errors(tmp_path, monkeypatch, error):
    root = tmp_path / "workspace"
    unreadable = root / "unreadable"
    unreadable.mkdir(parents=True)
    scope = vs.SessionScope("t1", str(root))
    scandir = os.scandir

    def scan_with_error(path):
        if Path(path) == unreadable:
            raise error
        return scandir(path)

    monkeypatch.setattr(vs.os, "scandir", scan_with_error)
    with pytest.raises(type(error), match="directory unavailable") as caught:
        scope.check(root, tree=True)
    assert caught.value is error
