"""Coarse ladders must lead with the direction that measured well.

The shift-window heuristic told the model that narrowing reduces false positives,
and its ladder listed the narrow rung before the wide one. The run followed that
advice: cycle 4 narrowed to ±200 and lost 2, and only in cycle 6 did it widen to
±2000 and gain 4 — the single largest step of the run. Two independent
measurements now say narrowing a search space under fixed FDR costs
identifications, because the spectra it excludes go to decoys instead.
"""
from __future__ import annotations

from topdown_agent.runtime.experimentalist.knobs import KNOB_BY_NAME


class TestShiftWindowLadder:
    def test_max_shift_widens_before_anything_else(self):
        ladder = KNOB_BY_NAME["max_shift"].ladder
        assert ladder[0] == 500.0, "first rung is the tool default"
        assert ladder[1] > 500.0, f"second rung must widen, got {ladder[1]}"

    def test_min_shift_widens_before_anything_else(self):
        ladder = KNOB_BY_NAME["min_shift"].ladder
        assert ladder[0] == -500.0
        assert ladder[1] < -500.0, f"second rung must widen, got {ladder[1]}"

    def test_no_narrowing_rung_is_offered(self):
        """Narrowing measured negative twice; it should not be a suggested step."""
        assert all(v <= -500.0 for v in KNOB_BY_NAME["min_shift"].ladder)
        assert all(v >= 500.0 for v in KNOB_BY_NAME["max_shift"].ladder)

    def test_heuristics_carry_the_measurement(self):
        for p in ("min_shift", "max_shift"):
            h = KNOB_BY_NAME[p].heuristic
            assert "收窄" in h and "decoy" in h, p


class TestLeverageIsStated:
    """Gap ranks knobs; it needs the measured outcome, in both directions."""

    def test_high_leverage_knobs_cite_a_measurement(self):
        for p in ("max_shift", "num_shift"):
            h = KNOB_BY_NAME[p].heuristic
            assert "实测" in h or "PFM 由" in h, p

    def test_shift_window_does_not_promise_a_sign(self):
        """One sample gained 4 and another lost 3; the heuristic must not pick one."""
        h = KNOB_BY_NAME["max_shift"].heuristic
        assert "45 升到 49" in h and "63 降到 60" in h
