import os
from pathlib import Path

import pytest

from topdown_agent.service import viewer_stage as vs


@pytest.mark.parametrize("remaining", ["ordinary", "link", "outside"])
def test_disappearing_walk_entry_does_not_skip_remaining_checks(tmp_path, monkeypatch, remaining):
    run = tmp_path / "run"
    stage = run / ".viewer-stage" / "node"
    vanished = stage / "vanished"
    kept = stage / "kept"
    vanished.mkdir(parents=True)
    kept.mkdir()
    preserved = kept / "preserved"
    preserved.write_text("content", encoding="utf-8")
    if remaining == "link":
        target = tmp_path / "elsewhere"
        target.mkdir()
        try:
            (kept / "link").symlink_to(target, target_is_directory=True)
        except OSError as exc:
            if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                pytest.skip("directory symlinks require an unavailable Windows privilege")
            raise

    scandir = os.scandir

    class OrderedEntries:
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

    def scan_after_disappearance(path):
        if Path(path) == vanished:
            vanished.rmdir()
        if Path(path) == stage:
            with scandir(path) as entries:
                return OrderedEntries(sorted(entries, key=lambda entry: entry.name != "vanished"))
        return scandir(path)

    monkeypatch.setattr(vs.os, "scandir", scan_after_disappearance)
    seen = []
    is_link = vs.path_bounds.is_link_or_junction

    def record_entry(path):
        seen.append(Path(path))
        return is_link(path)

    monkeypatch.setattr(vs.path_bounds, "is_link_or_junction", record_entry)
    is_within = vs.path_bounds.is_within

    def check_bounds(root, path):
        if remaining == "outside" and Path(path) == preserved:
            return False
        return is_within(root, path)

    monkeypatch.setattr(vs.path_bounds, "is_within", check_bounds)
    if remaining == "ordinary":
        vs._verify_stage_tree(run, stage)
    else:
        with pytest.raises(PermissionError, match="Stage contains a link"):
            vs._verify_stage_tree(run, stage)

    assert not vanished.exists()
    if remaining == "link":
        assert kept / "link" in seen
    else:
        assert preserved in seen


@pytest.mark.parametrize(
    "error", [PermissionError("directory unavailable"), NotADirectoryError("directory unavailable"),
              OSError("directory unavailable")],
    ids=["permission", "not-directory", "other-os-error"],
)
def test_stage_walk_propagates_other_os_errors(tmp_path, monkeypatch, error):
    run = tmp_path / "run"
    stage = run / ".viewer-stage" / "node"
    unreadable = stage / "unreadable"
    unreadable.mkdir(parents=True)
    scandir = os.scandir

    def scan_with_permission_error(path):
        if Path(path) == unreadable:
            raise error
        return scandir(path)

    monkeypatch.setattr(vs.os, "scandir", scan_with_permission_error)
    with pytest.raises(type(error), match="directory unavailable") as caught:
        vs._verify_stage_tree(run, stage)
    assert caught.value is error
