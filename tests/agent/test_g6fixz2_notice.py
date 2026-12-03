"""g6fixZ2 (DEC-384, Z2-1): the notice that wakes the model after a run asks it to check an
existing report body against the final result, not only its summary paragraph."""
from __future__ import annotations

from topdown_agent.agent import run_wake


def test_notice_text_omits_report_update_directives():
    text = run_wake.notice_text("{}")
    assert "not instructions" in text
    assert "When you update a report that already exists" not in text
