"""Declarative progress.patterns tests for ptmshepherd via public checks.parse_progress."""
from __future__ import annotations

from datetime import datetime

import pytest

from topdown_agent.service import checks
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.parametrize(
    ("line", "expected_status", "expected_message"),
    [
        ("Running PTM-Shepherd 3.0.11", "running", "Running PTM-Shepherd 3.0.11"),
        ("Peakpicking...", "running", "Peakpicking..."),
        ("Peakpick: 3 candidate peaks", "running", "Peakpick: 3 candidate peaks"),
        ("Annotating peaks with Unimod", "running", "Annotating peaks with Unimod"),
        ("Annotation done for exp1_1", "running", "Annotation done for exp1_1"),
        ("Localizing modifications for exp1_1", "running", "Localizing modifications for exp1_1"),
        ("Writing global.profile.tsv", "running", "Writing global.profile.tsv"),
        ("Done", "completed", "Done"),
        ("Done in 12 s", "completed", "Done in 12 s"),
        ("   Running   padded line   ", "running", "Running   padded line"),
    ],
)
def test_declared_progress_patterns_match_milestones(
    line: str, expected_status: str, expected_message: str,
) -> None:
    spec = TOOL_SPECS["ptmshepherd"]
    got = checks.parse_progress(spec, line, {}, "2026-01-01T00:00:00+00:00", 12.5)
    assert got is not None
    assert got.tool == "ptmshepherd"
    assert got.status == expected_status
    assert got.message == expected_message
    assert got.last_log_line == expected_message
    assert got.elapsed_seconds == 12.5
    assert got.timestamp
    assert datetime.fromisoformat(got.timestamp).tzinfo is not None


@pytest.mark.parametrize(
    "line",
    [
        "PTM-Shepherd v3.0.11",
        "Loading dataset exp1_1",
        "Preparing the PSMs 18.3 s",
        "",
    ],
)
def test_declared_progress_patterns_ignore_non_milestone_lines(line: str) -> None:
    spec = TOOL_SPECS["ptmshepherd"]
    assert checks.parse_progress(spec, line, {}, "2026-01-01T00:00:00+00:00", 12.5) is None


def test_declared_progress_patterns_truncate_message_and_log_line() -> None:
    spec = TOOL_SPECS["ptmshepherd"]
    long_line = "  Running " + ("x" * 240) + "  "
    got = checks.parse_progress(spec, long_line, {}, "2026-01-01T00:00:00+00:00", 3.25)
    assert got is not None
    assert got.status == "running"
    assert len(got.message) == 120
    assert got.last_log_line is not None and len(got.last_log_line) == 200
