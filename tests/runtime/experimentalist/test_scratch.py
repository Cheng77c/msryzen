"""Tests for runtime.experimentalist.scratch."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.scratch import ScratchPad


def test_append_creates_files(tmp_path: Path):
    sp = ScratchPad(tmp_path, "run-x")
    e = sp.append(
        cycle_id=1, tool="toppic", section="high_leverage",
        content="-l consistently +12% PFM on this dataset",
        evidence="cycles 1-3",
    )
    assert (tmp_path / "scratch.md").exists()
    assert (tmp_path / "scratch_audit.jsonl").exists()
    assert e.entry_id.startswith("k-scratch-toppic-")
    assert e.promotable is True


def test_append_multiple_and_list(tmp_path: Path):
    sp = ScratchPad(tmp_path, "run-y")
    sp.append(1, "toppic", "high_leverage", "entry 1", "ev1")
    sp.append(2, "toppic", "pitfalls", "entry 2", "ev2")
    sp.append(2, "topfd", "high_leverage", "entry 3", "ev3")

    all_entries = sp.list()
    assert len(all_entries) == 3

    toppic_only = sp.list(tool="toppic")
    assert len(toppic_only) == 2
    assert all(e.tool == "toppic" for e in toppic_only)

    hl_only = sp.list(section="high_leverage")
    assert len(hl_only) == 2

    both = sp.list(tool="toppic", section="pitfalls")
    assert len(both) == 1
    assert both[0].content.startswith("entry 2")


def test_get_by_id(tmp_path: Path):
    sp = ScratchPad(tmp_path, "run-z")
    e = sp.append(1, "toppic", "high_leverage", "specific content", "ev")
    found = sp.get(e.entry_id)
    assert found is not None
    assert found.entry_id == e.entry_id
    assert sp.get("nonexistent") is None


def test_section_validation(tmp_path: Path):
    sp = ScratchPad(tmp_path, "run-v")
    with pytest.raises(ValueError, match="section"):
        sp.append(1, "toppic", "bogus", "x", "y")  # type: ignore[arg-type]


def test_audit_jsonl(tmp_path: Path):
    sp = ScratchPad(tmp_path, "run-a")
    sp.append(1, "toppic", "high_leverage", "x", "y")
    sp.append(2, "topfd", "pitfalls", "z", "w")
    audit_lines = (tmp_path / "scratch_audit.jsonl").read_text().strip().split("\n")
    assert len(audit_lines) == 2
    parsed = [json.loads(l) for l in audit_lines]
    assert parsed[0]["op"] == "append"
    assert parsed[0]["tool"] == "toppic"
    assert parsed[1]["tool"] == "topfd"


def test_list_returns_empty_when_no_file(tmp_path: Path):
    sp = ScratchPad(tmp_path, "run-empty")
    assert sp.list() == []


def test_persistence_across_instances(tmp_path: Path):
    """Two ScratchPad instances on the same dir see the same entries."""
    sp1 = ScratchPad(tmp_path, "run-p")
    sp1.append(1, "toppic", "high_leverage", "from sp1", "ev")
    sp2 = ScratchPad(tmp_path, "run-p")
    assert len(sp2.list()) == 1
    assert sp2.list()[0].content.startswith("from sp1")
