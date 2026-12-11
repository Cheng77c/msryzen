"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _case_facts


def test_diaumpire_reports_each_tier_so_an_empty_one_is_visible(tmp_path: Path) -> None:
    """Zero spectra at one layer indicates mismatched isolation windows; totals alone would mask it."""
    facts = _case_facts("diaumpire", tmp_path)
    assert {Path(f).name: n for f, n in facts["spectra"]["files"].items()} == {
        "s_Q1.mzML": 900, "s_Q2.mzML": 400, "s_Q3.mzML": 120}
