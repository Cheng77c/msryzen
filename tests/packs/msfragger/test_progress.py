"""Declarative progress parsing contract for msfragger-closed."""
from __future__ import annotations

import pytest

from topdown_agent.service import checks
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.parametrize(
    ("line", "expected_status", "expected_cur", "expected_total", "expected_pct"),
    [
        ("\t\t[progress: 0/1459 (0%) - 0 spectra/s] 0.0s", "running", 0, 1459, 0.0),
        ("\t\t[progress: 730/1459 (50%) - 700 spectra/s] 1.0s", "running", 730, 1459, 50.0),
        ("\t\t[progress: 1000/1459 (68.5%) - 650 spectra/s] 1.5s", "running", 1000, 1459, 68.5),
        ("\t\t[progress: 1459/1459 (100%) - 686 spectra/s] 2.1s", "completed", 1459, 1459, 100.0),
        ("\t\t[progress: 1459/1459 (100.0%) - 686 spectra/s] 2.1s", "completed", 1459, 1459, 100.0),
        ("progress:  12 / 40 (30%)", "running", 12, 40, 30.0),
    ],
)
def test_progress_line_parses_counts_percent_and_status(
    line: str,
    expected_status: str,
    expected_cur: int,
    expected_total: int,
    expected_pct: float,
) -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    got = checks.parse_progress(spec, line, {}, "2026-01-01T00:00:00+00:00", 12.5)
    assert got is not None
    assert got.tool == "msfragger-closed"
    assert got.status == expected_status
    assert got.current == expected_cur
    assert got.total == expected_total
    assert got.percent == expected_pct
    assert got.message == f"searched {expected_cur}/{expected_total} spectra"
    assert got.elapsed_seconds == 12.5
    assert got.last_log_line == line.strip()[:200]
    assert got.timestamp


@pytest.mark.parametrize(
    "line",
    [
        "",
        "MSFragger version MSFragger-4.4",
        "1:STARTED: DB split 1 of 2",
        "Progress report: halfway there",
        "[progress: x/y (z%)]",
    ],
)
def test_non_progress_line_returns_none(line: str) -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    assert checks.parse_progress(spec, line, {}, "2026-01-01T00:00:00+00:00", 12.5) is None


def test_long_progress_line_truncates_last_log_line_to_200_chars() -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    line = "  [progress: 10/20 (50%)] " + "x" * 250
    got = checks.parse_progress(spec, line, {}, "2026-01-01T00:00:00+00:00", 1.0)
    assert got is not None
    assert len(got.last_log_line) == 200
    assert got.last_log_line == line.strip()[:200]
