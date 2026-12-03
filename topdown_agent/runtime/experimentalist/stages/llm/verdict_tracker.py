"""Two-stage verdict tracker (spec §3.5).

Single-cycle verdicts arrive as provisional_*. Two consecutive same-direction
provisional verdicts for the SAME hypothesis upgrade to confirmed/refuted.
Mixed directions downgrade to noisy and trigger a 2-cycle cooldown during
which the same hypothesis must not be re-proposed.

State is a flat list (serializable for RunState.metric_history piggyback).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .schemas import Verdict


_PROVISIONAL = {Verdict.provisional_confirmed, Verdict.provisional_refuted}
_TERMINAL_MAP = {
    Verdict.provisional_confirmed: Verdict.confirmed,
    Verdict.provisional_refuted: Verdict.refuted,
}
_COOLDOWN_CYCLES = 2


@dataclass(slots=True)
class VerdictTracker:
    """Owns the verdict log. Serializable via `log` field (list of dicts)."""
    log: list[dict[str, Any]] = field(default_factory=list)

    def upgrade(self, hypothesis_id: str, fresh: Verdict, cycle_id: int) -> Verdict:
        """Append fresh; return the EFFECTIVE verdict after upgrade rules."""
        prior_for_hyp = [e for e in self.log if e["hypothesis_id"] == hypothesis_id]
        effective = fresh

        if fresh in _PROVISIONAL and prior_for_hyp:
            last = prior_for_hyp[-1]
            last_verdict = Verdict(last["effective"])
            # Same direction → upgrade to terminal
            if fresh == last_verdict:
                effective = _TERMINAL_MAP[fresh]
            # Opposite direction → noisy
            elif {fresh, last_verdict} <= _PROVISIONAL:
                effective = Verdict.noisy

        self.log.append({
            "hypothesis_id": hypothesis_id,
            "fresh": fresh.value,
            "effective": effective.value,
            "cycle_id": cycle_id,
        })
        return effective

    def in_cooldown(self, hypothesis_id: str, cycle_id: int) -> bool:
        """A hypothesis is in cooldown for _COOLDOWN_CYCLES after a noisy verdict."""
        for e in reversed(self.log):
            if e["hypothesis_id"] != hypothesis_id:
                continue
            if e["effective"] == Verdict.noisy.value:
                return cycle_id - e["cycle_id"] <= _COOLDOWN_CYCLES
            # Found a non-noisy entry first → no active cooldown
            return False
        return False


__all__ = ["VerdictTracker"]
