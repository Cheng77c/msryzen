"""Declarative progress pattern tests for easypqp via public checks.parse_progress."""
from __future__ import annotations

from datetime import datetime

import pytest

from topdown_agent.service import checks
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.parametrize(
    "line",
    [
        "Converting /w/interact-a.pep.xml",
        "INFO: 12345 PSMs after FDR filtering",
        "Aligning retention times across runs",
        "Calibration finished: 8 runs",
        "Writing library to /w/out/easypqp_lib_openswath.tsv",
        "Building spectral library",
    ],
)
def test_easypqp_progress_matches_keywords_declaratively(line: str) -> None:
    """Declarative progress.patterns matches each easypqp milestone with UTC timestamp."""
    spec = TOOL_SPECS["easypqp"]
    assert spec.progress_patterns
    assert not hasattr(spec, "hooks")

    prog = checks.parse_progress(spec, f"  {line}  ", {}, "", 12.5)
    assert prog is not None
    assert prog.tool == "easypqp"
    assert prog.status == "running"
    assert prog.message == line
    assert prog.last_log_line == line
    assert prog.elapsed_seconds == 12.5
    assert prog.current is None and prog.total is None and prog.percent is None
    assert prog.timestamp
    assert datetime.fromisoformat(prog.timestamp).tzinfo is not None


@pytest.mark.parametrize(
    "line",
    [
        "easypqp convert: reading spectra /w/a.mzML",
        "2026-10-02 12:00:00 loading pickles",
        "",
        "Done",
    ],
)
def test_easypqp_progress_ignores_non_matching_lines(line: str) -> None:
    """Lines without milestone keywords return None."""
    spec = TOOL_SPECS["easypqp"]
    assert checks.parse_progress(spec, line, {}, "", 12.5) is None


def test_easypqp_progress_truncates_message_and_log_line() -> None:
    """Matched lines are stripped and truncated to 120 chars (message) and 200 chars (last_log_line)."""
    spec = TOOL_SPECS["easypqp"]
    long_line = "Converting " + ("x" * 240)
    prog = checks.parse_progress(spec, f"  {long_line}  ", {}, "", 4.25)
    assert prog is not None
    assert prog.message == long_line[:120]
    assert prog.last_log_line == long_line[:200]
