"""Tests for distinguishing partial vs failed supply scans and OS-specific discovery roots."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from topdown_agent import platform_layer
from topdown_agent.launcher import scan_dirs
from topdown_agent.service import tool_discovery, tool_supply
from topdown_agent.service.specs import TOOL_SPECS


def _join_detect_workers() -> None:
    for thread in list(threading.enumerate()):
        if thread.name.startswith("tool-detect"):
            thread.join(timeout=15.0)


@pytest.fixture(autouse=True)
def _clean_supply_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    tool_supply._reset_for_tests()
    monkeypatch.setattr(tool_supply, "_probe_runtimes", lambda: {"java": False, "dotnet": False, "dotnet_majors": []})
    yield
    _join_detect_workers()
    tool_supply.flush_cache(timeout=5.0)
    tool_supply._reset_for_tests()


def test_depth_limit_stopped_scan_with_no_errors_reports_partial_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports = [
        {
            "root": str(tmp_path / "Downloads"),
            "stop_reason": "limit",
            "limit": "depth",
            "visited": 100,
            "results": 50,
            "unreadable": 0,
            "vanished": 0,
            "pruned": 3,
            "elapsed_seconds": 0.1,
        }
    ]
    monkeypatch.setattr(
        tool_discovery,
        "discover",
        lambda *_a, **_k: tool_discovery.DiscoveryResults([], reports),
    )

    tool_supply.detect(root=tmp_path, budget=5.0)
    _join_detect_workers()
    state = tool_supply.summary(root=tmp_path)

    assert state["complete"] is True
    assert state["settled"] is True
    assert state["failed"] is False
    assert state["partial"] is True


def test_limit_stopped_scan_keeps_snapshot_incomplete_and_unfound_tool_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports = [
        {
            "root": str(tmp_path / "programs"),
            "stop_reason": "limit",
            "limit": "entries",
            "visited": 100,
            "results": 10,
            "unreadable": 0,
            "vanished": 0,
            "pruned": 0,
            "elapsed_seconds": 0.1,
        }
    ]
    monkeypatch.setattr(
        tool_discovery,
        "discover",
        lambda *_a, **_k: tool_discovery.DiscoveryResults([], reports),
    )

    tool_supply.detect(root=tmp_path, budget=5.0)
    _join_detect_workers()

    snap = tool_supply.snapshot(tmp_path)
    assert snap is not None
    assert snap.complete is False
    resolved = tool_supply.resolve(TOOL_SPECS["sage"], root=tmp_path, bundled_tools=frozenset())
    assert resolved.state == tool_supply.UNVERIFIED

    state = tool_supply.summary(root=tmp_path)
    assert state["complete"] is True
    assert state["settled"] is True
    assert state["partial"] is True
    assert state["failed"] is False


def test_in_progress_scan_reports_not_complete_and_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()

    def _blocked(*_a: object, **_k: object) -> tool_discovery.DiscoveryResults:
        entered.set()
        release.wait(10.0)
        return tool_discovery.DiscoveryResults([], [])

    monkeypatch.setattr(tool_discovery, "discover", _blocked)
    try:
        snap = tool_supply.detect(root=tmp_path, budget=0.05)
        assert entered.wait(5.0)
        assert snap.complete is False
        state = tool_supply.summary(root=tmp_path)
        assert state["complete"] is False
        assert state["partial"] is False
        assert state["failed"] is False
    finally:
        release.set()
        _join_detect_workers()


def test_scan_raising_exception_reports_failed_not_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*_a: object, **_k: object) -> tool_discovery.DiscoveryResults:
        raise RuntimeError("disk I/O failure")

    monkeypatch.setattr(tool_discovery, "discover", _boom)

    tool_supply.detect(root=tmp_path, budget=5.0)
    _join_detect_workers()
    state = tool_supply.summary(root=tmp_path)

    assert state["complete"] is False
    assert state["settled"] is False
    assert state["failed"] is True
    assert state["partial"] is False


def test_scan_with_unreadable_errors_reports_failed_not_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports = [
        {
            "root": str(tmp_path / "Downloads"),
            "stop_reason": "limit",
            "limit": "depth",
            "visited": 10,
            "results": 2,
            "unreadable": 2,
            "vanished": 0,
            "pruned": 0,
            "elapsed_seconds": 0.05,
        }
    ]
    monkeypatch.setattr(
        tool_discovery,
        "discover",
        lambda *_a, **_k: tool_discovery.DiscoveryResults([], reports),
    )

    tool_supply.detect(root=tmp_path, budget=5.0)
    _join_detect_workers()
    state = tool_supply.summary(root=tmp_path)

    assert state["complete"] is False
    assert state["settled"] is False
    assert state["failed"] is True
    assert state["partial"] is False


def test_complete_scan_reports_complete_and_neither_partial_nor_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        tool_discovery,
        "discover",
        lambda *_a, **_k: tool_discovery.DiscoveryResults([], []),
    )

    tool_supply.detect(root=tmp_path, budget=5.0)
    _join_detect_workers()
    state = tool_supply.summary(root=tmp_path)

    assert state["complete"] is True
    assert state["settled"] is True
    assert state["partial"] is False
    assert state["failed"] is False


def test_default_scan_roots_excludes_posix_paths_on_windows_and_preserves_linux(tmp_path: Path) -> None:
    home = tmp_path / "user"
    for sub in ("tools", "opt", "Downloads", ".local/share"):
        (home / sub).mkdir(parents=True)

    win_roots = platform_layer.default_scan_roots(home=home, is_windows=True)
    win_strs = [str(p) for p in win_roots]
    assert "/opt" not in win_strs
    assert "/usr/local" not in win_strs
    assert str(home / "opt") not in win_strs
    assert str(home / ".local" / "share") not in win_strs
    assert str(home / "tools") in win_strs
    assert str(home / "Downloads") in win_strs

    linux_roots = platform_layer.default_scan_roots(home=home, is_windows=False)
    assert linux_roots == (
        Path("/opt"),
        Path("/usr/local"),
        home / "tools",
        home / "opt",
        home / "Downloads",
        home / ".local" / "share",
    )


def test_scan_dirs_default_excludes_posix_roots_on_windows(tmp_path: Path) -> None:
    home = tmp_path / "user"
    for sub in ("tools", "opt", "Downloads", ".local/share"):
        (home / sub).mkdir(parents=True)

    win_dirs = scan_dirs.default_linux_scan_dirs(home=home, is_windows=True)
    assert "/opt" not in win_dirs
    assert "/usr/local" not in win_dirs
    assert str(home / "opt") not in win_dirs
    assert str(home / ".local" / "share") not in win_dirs
    assert win_dirs == [str(home / "tools"), str(home / "Downloads")]
