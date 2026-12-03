"""Bounded workspace disk measurement, soft limits, and TTL comment cleanup (L9-W5)."""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

from topdown_agent.agent import tool_result_storage as trs
from topdown_agent.service import bounded_walk
from topdown_agent.workspace import disk, layout


def _patch_soft_limit(monkeypatch: pytest.MonkeyPatch, rel: str, limit: int) -> None:
    updated = tuple(replace(entry, soft_limit_bytes=limit) if entry.rel == rel else entry for entry in layout.DIRS)
    monkeypatch.setattr(layout, "DIRS", updated)


def test_disk_scratch_over_lists_top_five_and_keeps_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_soft_limit(monkeypatch, "scratch", 100)
    monkeypatch.setattr(disk, "volume_usage", lambda _p: (1000 << 30, 100 << 30, 900 << 30))

    thread_id = "t-scratch"
    scratch = layout.scratch_dir(tmp_path, thread_id)
    sizes = [10, 20, 30, 40, 50, 60, 70]
    created: list[Path] = []
    for idx, size in enumerate(sizes):
        target = scratch / f"sub-{idx}" / f"item-{idx}.bin"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * size)
        created.append(target)

    events = disk.measure_workspace_disk(tmp_path, thread_id)
    assert len(events) == 1
    ev = events[0]
    assert ev.kind == "disk_scratch_over"
    assert ev.scope == f"{layout.SCRATCH_DIR}/{thread_id}"
    assert ev.used_bytes == sum(sizes)
    assert ev.limit_bytes == 100
    assert ev.incomplete is False
    assert ev.suggested_actions
    assert ev.top == tuple(
        {"path": f"sub-{idx}/item-{idx}.bin", "bytes": sizes[idx]} for idx in (6, 5, 4, 3, 2)
    )
    assert all(p.exists() for p in created)


def test_disk_state_over_lists_top_items_and_keeps_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_soft_limit(monkeypatch, "state/threads", 50)
    monkeypatch.setattr(disk, "volume_usage", lambda _p: (1000 << 30, 100 << 30, 900 << 30))

    thread_id = "t-state"
    state_dir = layout.thread_state_dir(tmp_path, thread_id) / "tool-results"
    state_dir.mkdir(parents=True)
    big = state_dir / "call-1.txt"
    big.write_bytes(b"a" * 80)

    events = disk.measure_workspace_disk(tmp_path, thread_id)
    assert len(events) == 1
    ev = events[0]
    assert ev.kind == "disk_state_over"
    assert ev.scope == f"{layout.THREADS_DIR}/{thread_id}"
    assert ev.used_bytes == 80
    assert ev.limit_bytes == 50
    assert ev.top == ({"path": "tool-results/call-1.txt", "bytes": 80},)
    assert big.exists()


def test_disk_usage_marks_incomplete_on_timeout_and_entry_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = layout.scratch_dir(tmp_path, "t-inc")
    scratch.mkdir(parents=True)
    for idx in range(4):
        (scratch / f"f{idx}.bin").write_bytes(b"y" * 40)

    def _partial_timeout(*_args, **_kwargs):
        yield str(scratch), [], ["f0.bin", "f1.bin"]
        raise bounded_walk.TraversalIncomplete("timeout")

    monkeypatch.setattr(bounded_walk, "walk", _partial_timeout)
    usage = disk.dir_usage(scratch, timeout_seconds=0.01)
    assert usage.incomplete is True
    assert usage.used_bytes == 80
    assert len(usage.top) == 2

    _patch_soft_limit(monkeypatch, "scratch", 50)
    monkeypatch.setattr(disk, "volume_usage", lambda _p: (1000 << 30, 100 << 30, 900 << 30))
    over_events = disk.measure_workspace_disk(tmp_path, "t-inc")
    assert len(over_events) == 1 and over_events[0].incomplete is True

    _patch_soft_limit(monkeypatch, "scratch", 100)
    under_events = disk.measure_workspace_disk(tmp_path, "t-inc")
    assert under_events == ()


def test_disk_usage_hits_real_bounded_walk_entry_limit(tmp_path: Path) -> None:
    target = tmp_path / "many"
    target.mkdir()
    for idx in range(5):
        (target / f"item-{idx}.bin").write_bytes(b"q" * 16)

    usage = disk.dir_usage(target, max_entries=1)
    assert usage.incomplete is True
    assert usage.used_bytes < 5 * 16


def test_disk_usage_ignores_symlinks_and_deduplicates_hardlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"z" * 500)
    target = tmp_path / "ws" / ".msryzen/scratch/t-links"
    target.mkdir(parents=True)
    (target / "sym.bin").symlink_to(outside)
    real_file = target / "real.bin"
    real_file.write_bytes(b"r" * 40)
    os.link(real_file, target / "hard.bin")

    usage = disk.dir_usage(target)
    assert usage.used_bytes == 40
    assert usage.incomplete is False


@pytest.mark.parametrize(
    ("total_gb", "free_gb", "expect_low", "expected_limit_gb"),
    [
        (1000, 50, True, 100),   # < 10%
        (50, 15, True, 20),      # < 20 GiB
        (500, 100, False, 50),   # >= 10% and >= 20 GiB
    ],
)
def test_disk_volume_low_checks_ratio_and_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    total_gb: int,
    free_gb: int,
    expect_low: bool,
    expected_limit_gb: int,
) -> None:
    total = total_gb << 30
    free = free_gb << 30
    used = total - free
    monkeypatch.setattr(disk, "volume_usage", lambda _p: (total, used, free))

    events = disk.measure_workspace_disk(tmp_path, "t-vol")
    if not expect_low:
        assert events == ()
        return
    assert len(events) == 1
    ev = events[0]
    assert ev.kind == "disk_volume_low"
    assert ev.scope == "volume"
    assert ev.used_bytes == used
    assert ev.free_bytes == free
    assert ev.total_bytes == total
    assert ev.limit_bytes == expected_limit_gb << 30
    assert ev.suggested_actions


def test_tool_result_storage_no_longer_claims_ttl_cleanup() -> None:
    doc = trs.read_tool_result.__doc__ or ""
    assert "TTL" not in doc
    assert "state/threads/<thread>/" in doc
