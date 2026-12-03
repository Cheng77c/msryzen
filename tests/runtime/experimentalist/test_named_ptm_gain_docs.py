"""X-P2B: the selection-stage named-PTM gain threshold and the adoption rule are documented as distinct."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime.experimentalist import ptm_evidence

ROOT = Path(__file__).resolve().parents[3]


def test_readme_states_the_relationship_between_the_two_thresholds() -> None:
    text = (ROOT / "scripts/experimentalist/README.md").read_text(encoding="utf-8")
    assert "MIN_NAMED_PTM_GAIN" in text and "i_n > b_n" in text


def test_threshold_comment_points_to_the_adoption_rule() -> None:
    src = Path(ptm_evidence.__file__).read_text(encoding="utf-8")
    head = src.split("MIN_NAMED_PTM_GAIN = 2", 1)[0].rsplit("\n\n", 1)[-1]
    assert "i_n > b_n" in head
