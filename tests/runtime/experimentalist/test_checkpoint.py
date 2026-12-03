"""Tests for runtime.experimentalist.checkpoint."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import (
    CheckpointManager,
    RunState,
)


def test_save_and_load_latest(tmp_path: Path):
    cp = CheckpointManager(tmp_path)
    state = RunState(
        run_id="r1",
        cycle_id=3,
        best_metric_values={"pfm": 1750.0},
        metric_history={"pfm": [1500.0, 1620.0, 1750.0]},
        novel_combos_discovered=4,
        in_flight_proposal_ids=["p-7", "p-8"],
        scratch_entry_count=2,
        cpu_hours_used=5.2,
        wall_clock_hours_used=6.0,
        hours_since_last_user_response=1.5,
    )
    path = cp.save(state)
    assert path.exists()
    loaded = cp.load_latest()
    assert loaded == state


def test_load_latest_returns_highest_cycle(tmp_path: Path):
    cp = CheckpointManager(tmp_path)
    cp.save(RunState(run_id="r2", cycle_id=1))
    cp.save(RunState(run_id="r2", cycle_id=5))
    cp.save(RunState(run_id="r2", cycle_id=3))
    loaded = cp.load_latest()
    assert loaded is not None
    assert loaded.cycle_id == 5


def test_load_latest_no_dir(tmp_path: Path):
    cp = CheckpointManager(tmp_path / "doesnt-exist")
    assert cp.load_latest() is None


def test_load_latest_empty_dir(tmp_path: Path):
    cp = CheckpointManager(tmp_path)
    cp._dir.mkdir(parents=True)  # type: ignore[attr-defined]
    assert cp.load_latest() is None


def test_atomic_no_tmp_files_after_save(tmp_path: Path):
    cp = CheckpointManager(tmp_path)
    cp.save(RunState(run_id="r3", cycle_id=1))
    assert list((tmp_path / "checkpoints").glob(".cycle_*.tmp")) == []


def test_list_cycles(tmp_path: Path):
    cp = CheckpointManager(tmp_path)
    for c in [3, 1, 5]:
        cp.save(RunState(run_id="r4", cycle_id=c))
    assert cp.list_cycles() == [1, 3, 5]


def test_overwrite_same_cycle_is_atomic(tmp_path: Path):
    """Saving the same cycle_id twice should leave a valid file (not corrupt)."""
    cp = CheckpointManager(tmp_path)
    cp.save(RunState(run_id="r5", cycle_id=2, novel_combos_discovered=1))
    cp.save(RunState(run_id="r5", cycle_id=2, novel_combos_discovered=99))
    loaded = cp.load_latest()
    assert loaded is not None
    assert loaded.novel_combos_discovered == 99


def test_json_round_trip_preserves_dataclass_defaults(tmp_path: Path):
    cp = CheckpointManager(tmp_path)
    minimal = RunState(run_id="rmin", cycle_id=1)
    cp.save(minimal)
    loaded = cp.load_latest()
    assert loaded == minimal


def test_payload_is_human_readable(tmp_path: Path):
    cp = CheckpointManager(tmp_path)
    cp.save(RunState(run_id="rh", cycle_id=1, best_metric_values={"pfm": 1.5}))
    p = next((tmp_path / "checkpoints").glob("cycle_*.json"))
    body = p.read_text()
    # Pretty-printed JSON: contains newlines and sorted keys
    assert "\n" in body
    payload = json.loads(body)
    assert payload["run_id"] == "rh"
