"""Two-stage verdict upgrade logic (spec §3.5)."""
from __future__ import annotations

from topdown_agent.runtime.experimentalist.stages.llm.schemas import Verdict
from topdown_agent.runtime.experimentalist.stages.llm.verdict_tracker import (
    VerdictTracker,
)


def test_first_cycle_stays_provisional():
    t = VerdictTracker(log=[])
    v = t.upgrade("hyp-1", Verdict.provisional_confirmed, cycle_id=1)
    assert v == Verdict.provisional_confirmed
    assert len(t.log) == 1


def test_two_consecutive_same_direction_upgrades_to_confirmed():
    t = VerdictTracker(log=[])
    t.upgrade("hyp-1", Verdict.provisional_confirmed, cycle_id=1)
    v = t.upgrade("hyp-1", Verdict.provisional_confirmed, cycle_id=2)
    assert v == Verdict.confirmed


def test_mixed_directions_downgrade_to_noisy_and_cooldown():
    t = VerdictTracker(log=[])
    t.upgrade("hyp-1", Verdict.provisional_confirmed, cycle_id=1)
    v = t.upgrade("hyp-1", Verdict.provisional_refuted, cycle_id=2)
    assert v == Verdict.noisy
    assert t.in_cooldown("hyp-1", cycle_id=3)
    assert t.in_cooldown("hyp-1", cycle_id=4)
    # Cooldown expires after 2 cycles
    assert not t.in_cooldown("hyp-1", cycle_id=5)


def test_different_hypothesis_does_not_upgrade():
    t = VerdictTracker(log=[])
    t.upgrade("hyp-1", Verdict.provisional_confirmed, cycle_id=1)
    v = t.upgrade("hyp-2", Verdict.provisional_confirmed, cycle_id=2)
    assert v == Verdict.provisional_confirmed  # different hyp, no upgrade
