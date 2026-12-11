"""Declarative progress parsing contract for diatracer."""
from __future__ import annotations

import pytest

from topdown_agent.service import checks
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.parametrize(
    ("line", "expected_status"),
    [
        ("Reading /work/raw/sample.d", "running"),
        ("Found 1234 MS1 frames and 45678 diaPASEF windows", "running"),
        ("Processing frame 100/1234", "running"),
        ("Apex detection finished", "running"),
        ("Writing sample_diatracer.mzML", "running"),
        ("MS2 pseudo spectra extracted", "running"),
        ("Done in 123 s", "completed"),
    ],
)
def test_progress_milestones_match_declaratively(line: str, expected_status: str) -> None:
    spec = TOOL_SPECS["diatracer"]
    assert not hasattr(spec, "hooks")
    prog = checks.parse_progress(spec, f"  {line}  ", {}, "", 12.5)
    assert prog is not None
    assert prog.tool == "diatracer"
    assert prog.status == expected_status
    assert prog.message == line[:120]
    assert prog.last_log_line == line[:200]
    assert prog.elapsed_seconds == 12.5
    assert prog.timestamp != ""


@pytest.mark.parametrize("line", ["diaTracer 2.2.1", "WARNING: low memory", "", "total time 99 s"])
def test_non_milestone_lines_return_none(line: str) -> None:
    spec = TOOL_SPECS["diatracer"]
    assert checks.parse_progress(spec, line, {}, "", 12.5) is None
