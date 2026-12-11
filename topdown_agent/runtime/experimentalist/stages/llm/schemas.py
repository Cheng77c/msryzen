"""Pydantic output schemas for LLM stages."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...tool_roles import DECONV_TOOL, SEARCH_TOOL

PlanKind = Literal["explore", "exploit"]


class Plan(BaseModel):
    """One candidate: what to change relative to the incumbent configuration."""
    changes: dict[str, Any] = Field(
        ...,
        description="Knobs to change relative to the CURRENT INCUMBENT, keyed '<tool>.<param>' "
                    f"(e.g. {{'{SEARCH_TOOL}.num_shift': 2}} or {{'{DECONV_TOOL}.ms_one_sn_ratio': 1.5}}). Everything "
                    "not named stays at the incumbent's value. Only knobs of this cycle's block. "
                    "One knob per plan unless the plan tests a named interaction. "
                    f"The PTM axis is '{SEARCH_TOOL}.ptm_strategy' / '{SEARCH_TOOL}.variable_ptms'.",
    )
    knob: str = Field(
        "", description="The hypothesis knob this plan tests, '<tool>.<param>' (empty if none).",
    )
    plan_kind: PlanKind
    justification: str = Field(..., description="Why this plan; cite a trial id or an evidence line.")


class DesignOutput(BaseModel):
    plans: list[Plan] = Field(..., min_length=1, max_length=3)


# ---------- Phase B: Gap / Hypothesize / Reflect ----------

class Verdict(str, Enum):
    """Reflect-stage verdict states (spec §3.5)."""
    provisional_confirmed = "provisional_confirmed"
    provisional_refuted   = "provisional_refuted"
    confirmed             = "confirmed"
    refuted               = "refuted"
    noisy                 = "noisy"
    inconclusive          = "inconclusive"


_NoteSection = Literal["high_leverage", "pitfalls", "not_a_lever"]


class GapOutput(BaseModel):
    """LLM Gap output — ranked knobs to explore next, with optional priors."""
    knobs: list[dict[str, Any]] = Field(..., min_length=1, max_length=5,
        description="Each: {name: '<tool>.<param>', rationale: str, values?: [prior values worth "
                    "testing, most promising first]}")
    should_stop: bool = Field(False, description="True → the search has nothing left worth a cycle")


class Hypothesis(BaseModel):
    """One falsifiable causal hypothesis. Spec §3.5: falsifier MUST be direction+pct."""
    knob: str
    claim: str
    mechanism: str = Field(..., min_length=10,
        description="Why this knob affects PFM. ≥10 chars to reject empty/'n/a'.")
    expected_direction: Literal["up", "down"]
    expected_pct: int = Field(..., ge=1, le=100,
        description="Magnitude of expected change in %. ≥1 to reject vague hypotheses.")
    falsifier: str = Field(..., min_length=10,
        description="Concrete condition under which hypothesis is wrong.")
    confidence: float = Field(..., ge=0.0, le=1.0)


class HypothesisOutput(BaseModel):
    hypotheses: list[Hypothesis] = Field(..., min_length=1, max_length=3)


class ReflectNote(BaseModel):
    section: _NoteSection
    content: str = Field(..., min_length=5)


class ReflectOutput(BaseModel):
    """LLM Reflect output — interpretation only. The verdict is computed from the
    ledger's paired comparison before the model is called; the model may add
    notes, and a note quoting a number the evidence did not contain is dropped."""
    note_lines: list[ReflectNote] = Field(default_factory=list, max_length=3)
