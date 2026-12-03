"""Pydantic schemas for Gap/Hypothesize/Reflect — Phase B."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from topdown_agent.runtime.experimentalist.stages.llm.schemas import (
    GapOutput, Hypothesis, HypothesisOutput, ReflectOutput, Verdict,
)


def test_gap_output_requires_knobs():
    g = GapOutput(knobs=[{"name": "num_shift", "rationale": "未试过 3"}])
    assert g.knobs[0]["name"] == "num_shift"
    with pytest.raises(ValidationError):
        GapOutput(knobs=[])  # min_length=1


def test_hypothesis_requires_falsifier_with_direction_and_pct():
    h = Hypothesis(
        knob="num_shift", claim="raising lifts PFM",
        mechanism="more PTM slots",
        expected_direction="up", expected_pct=5,
        falsifier="PFM drops ≥ 5%",
        confidence=0.7,
    )
    assert h.expected_direction == "up"
    # expected_pct must be ≥ 1 (no vague hypotheses)
    with pytest.raises(ValidationError):
        Hypothesis(
            knob="x", claim="c", mechanism="m",
            expected_direction="up", expected_pct=0,
            falsifier="something",
            confidence=0.5,
        )
    # expected_direction whitelist
    with pytest.raises(ValidationError):
        Hypothesis(
            knob="x", claim="c", mechanism="m",
            expected_direction="sideways", expected_pct=5,
            falsifier="f",
            confidence=0.5,
        )


def test_reflect_output_carries_notes_only():
    """The verdict is computed from the ledger; the model's output is notes."""
    r = ReflectOutput(note_lines=[{"section": "high_leverage", "content": "num_shift=2 lift"}])
    assert r.note_lines[0].section == "high_leverage"
    assert "verdict" not in ReflectOutput.model_fields
    # invalid section rejected
    with pytest.raises(ValidationError):
        ReflectOutput(note_lines=[{"section": "random_section", "content": "x"}])