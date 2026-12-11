"""Tests verifying compare_io.write_files uses directory lock files when dir_fd is unsupported."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

from topdown_agent.platform_layer import fd as fd_helpers
from topdown_agent.platform_layer import file_lock
from topdown_agent.runtime import compare_io


def test_write_files_uses_locked_directory_when_dir_fd_disabled(tmp_path: Path, monkeypatch) -> None:
    """When use_dir_fd() is False (Windows), write_files must use locked_directory, not lock_fd."""
    group = tmp_path / "group"
    group.mkdir()
    locked_calls: list[tuple[Path, bool]] = []
    in_locked_dir = False
    direct_lock_fd_calls: list[int] = []
    real_locked_dir = file_lock.locked_directory
    real_lock_fd = file_lock.lock_fd

    @contextlib.contextmanager
    def _spy_locked_directory(directory, *, nofollow: bool = False):
        nonlocal in_locked_dir
        locked_calls.append((Path(directory), nofollow))
        in_locked_dir = True
        try:
            with real_locked_dir(directory, nofollow=nofollow) as yielded:
                yield yielded
        finally:
            in_locked_dir = False

    def _spy_lock_fd(fd: int, *, blocking: bool = True) -> bool:
        if not in_locked_dir:
            direct_lock_fd_calls.append(fd)
        return real_lock_fd(fd, blocking=blocking)

    monkeypatch.setattr(fd_helpers, "use_dir_fd", lambda: False)
    monkeypatch.setattr(file_lock, "lock_fd", _spy_lock_fd)
    monkeypatch.setattr(file_lock, "locked_directory", _spy_locked_directory)

    doc = {
        "schema": 1,
        "compare_id": "cmp_winlock01",
        "baseline": "a",
        "members": [{"tab_id": "a", "title": "A"}],
        "dataset_check": {"detail": "ok"},
        "metrics": [],
        "steps": [],
        "overlap": [],
        "warnings": [],
    }
    written = compare_io.write_files(doc, group)

    expected_dir = (group / ".run" / "compare" / "cmp_winlock01").resolve()
    assert direct_lock_fd_calls == []
    assert len(locked_calls) == 1
    assert locked_calls[0][0].resolve() == expected_dir
    assert locked_calls[0][1] is True
    assert Path(written["json"]).is_file()
    assert Path(written["md"]).is_file()
    assert json.loads(Path(written["json"]).read_text(encoding="utf-8"))["compare_id"] == "cmp_winlock01"
