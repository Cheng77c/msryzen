"""Unit tests for persistent custom scan directories and PosixSource integration."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from topdown_agent.launcher.paths import LauncherError
from topdown_agent.launcher.scan_dirs import (
    MAX_CUSTOM_SCAN_DIRS,
    SCAN_DIRS_FILENAME,
    add_custom_scan_dir,
    default_linux_scan_dirs,
    read_custom_scan_dirs,
    remove_custom_scan_dir,
)
from topdown_agent.service import tool_discovery


def test_default_linux_scan_dirs_returns_existing_unique_roots_in_order(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / "tools").mkdir(parents=True)
    (home / "Downloads").mkdir(parents=True)
    (home / ".local" / "share").mkdir(parents=True)
    # Symlink ~/opt -> ~/tools to verify deduplication preserves order.
    (home / "opt").symlink_to(home / "tools")

    dirs = default_linux_scan_dirs(home=home)
    for sys_root in ("/opt", "/usr/local"):
        if Path(sys_root).is_dir():
            assert sys_root in dirs
    assert str(home / "tools") in dirs
    assert str(home / "Downloads") in dirs
    assert str(home / ".local" / "share") in dirs
    assert str(home / "opt") not in dirs
    assert dirs.index(str(home / "tools")) < dirs.index(str(home / "Downloads"))
    assert dirs.index(str(home / "Downloads")) < dirs.index(str(home / ".local" / "share"))


def test_add_read_remove_custom_scan_dirs_roundtrip_and_dedup(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    d1 = tmp_path / "tools-a"
    d2 = tmp_path / "tools-b"
    d1.mkdir()
    d2.mkdir()

    assert read_custom_scan_dirs(state_dir) == []
    after1 = add_custom_scan_dir(state_dir, str(d1))
    assert after1 == [str(d1.resolve())]
    after2 = add_custom_scan_dir(state_dir, str(d2))
    assert after2 == [str(d1.resolve()), str(d2.resolve())]
    # Adding an already-registered directory is idempotent.
    assert add_custom_scan_dir(state_dir, str(d1)) == [str(d1.resolve()), str(d2.resolve())]

    stored = json.loads((state_dir / SCAN_DIRS_FILENAME).read_text(encoding="utf-8"))
    assert stored["schema"] == 1
    assert stored["custom_dirs"] == [str(d1.resolve()), str(d2.resolve())]

    # Removal works even if the directory was already removed from disk.
    d1.rmdir()
    remaining = remove_custom_scan_dir(state_dir, str(d1))
    assert remaining == [str(d2.resolve())]
    assert read_custom_scan_dirs(state_dir) == [str(d2.resolve())]


@pytest.mark.parametrize(
    "bad_path",
    ["", "   ", "relative/path", "./local", "/tmp/bad\x00dir", "/tmp/bad\ndir", "/tmp/bad\x1fdir"],
)
def test_add_custom_scan_dir_rejects_invalid_strings(tmp_path: Path, bad_path: str) -> None:
    with pytest.raises(LauncherError):
        add_custom_scan_dir(tmp_path / "state", bad_path)


def test_add_custom_scan_dir_rejects_missing_non_dir_and_over_limit(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    with pytest.raises(LauncherError, match="exist"):
        add_custom_scan_dir(state_dir, str(tmp_path / "does-not-exist"))

    reg_file = tmp_path / "not-a-dir.txt"
    reg_file.write_text("hi", encoding="utf-8")
    with pytest.raises(LauncherError, match="directory"):
        add_custom_scan_dir(state_dir, str(reg_file))

    for idx in range(MAX_CUSTOM_SCAN_DIRS):
        d = tmp_path / f"dir-{idx:02d}"
        d.mkdir()
        add_custom_scan_dir(state_dir, str(d))
    overflow = tmp_path / "dir-overflow"
    overflow.mkdir()
    with pytest.raises(LauncherError, match="maximum"):
        add_custom_scan_dir(state_dir, str(overflow))


def test_read_custom_scan_dirs_fails_open_on_corrupt_json(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / SCAN_DIRS_FILENAME).write_text("{corrupt", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        assert read_custom_scan_dirs(state_dir) == []
    assert any("scan-dirs" in rec.message or "corrupt" in rec.message for rec in caplog.records)


def test_posix_source_includes_custom_dirs_and_discovers_sage_and_percolator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "state"
    custom = tmp_path / "my-tools"
    (custom / "bin").mkdir(parents=True)
    sage_bin = custom / "bin" / "sage"
    perc_bin = custom / "bin" / "percolator"
    for p in (sage_bin, perc_bin):
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)

    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))
    add_custom_scan_dir(state_dir, str(custom))

    src = tool_discovery.PosixSource()
    common = src.common_dirs()
    assert str(custom.resolve()) in common

    # Corrupt scan-dirs.json must fail-open without breaking PosixSource.common_dirs().
    (state_dir / SCAN_DIRS_FILENAME).write_text("{broken", encoding="utf-8")
    assert isinstance(src.common_dirs(), list)

    # Restore valid custom dir and verify sage + percolator are discovered by KNOWN_TOOLS.
    (state_dir / SCAN_DIRS_FILENAME).unlink()
    add_custom_scan_dir(state_dir, str(custom))
    monkeypatch.setattr(src, "path_dirs", lambda: [])
    monkeypatch.setattr(src, "common_dirs", lambda: [str(custom.resolve())])
    found = {c.tool: c.path for c in tool_discovery.discover(src)}
    assert found.get("sage") == str(sage_bin)
    assert found.get("percolator") == str(perc_bin)
