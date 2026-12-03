"""Variable modifications as a composed set, driven by the shifts a run observed.

`ptm_strategy` offered six canned scenarios over a 17-entry dictionary, so the
reachable variable-modification space was about thirteen points out of 2**17 —
and the 43-sample benchmark never left `unknown_only` in 583 of 588 searches.
Composition alone would only make that space large, not searchable; the shift
masses TopPIC already reports are what makes a specific composition falsifiable.
"""
from __future__ import annotations

import pytest

from topdown_agent.runtime.experimentalist import knobs
from topdown_agent.runtime.experimentalist.ptm_protocol import (
    PTMLoaderError,
    suggest_protocol,
)


class TestComposition:
    def test_explicit_ptm_set_builds_a_mod_file(self):
        p = suggest_protocol("methyl+dimethyl+trimethyl", num_shift=1)
        assert p.num_shift == 1
        body = [l for l in p.mod_file_text.splitlines() if l and not l.startswith("#")]
        assert len(body) == 3
        assert all("," in l for l in body)
        assert p.scenario is None

    def test_composition_order_does_not_change_the_file(self):
        """Same set must fingerprint identically, or dedup counts it twice."""
        a = suggest_protocol("acetyl+phospho", num_shift=1).mod_file_text
        b = suggest_protocol("phospho+acetyl", num_shift=1).mod_file_text
        assert a == b

    def test_scenario_forms_still_work(self):
        p = suggest_protocol("histone_hybrid", num_shift=1)
        assert p.scenario == "histone"
        assert p.mod_file_text

    def test_unknown_only_is_unchanged(self):
        p = suggest_protocol("unknown_only", num_shift=2)
        assert p.num_shift == 2 and p.mod_file_text == ""

    def test_unknown_ptm_id_is_rejected(self):
        with pytest.raises(PTMLoaderError, match="unknown PTM"):
            suggest_protocol("acetyl+not_a_ptm", num_shift=1)

    def test_composition_respects_caller_num_shift(self):
        """Composition is orthogonal to the shift budget; it must not override it."""
        assert suggest_protocol("acetyl", num_shift=2).num_shift == 2

    def test_knob_is_registered_and_runnable(self):
        assert knobs.class_of("variable_ptms") is knobs.ParamClass.TUNABLE
        assert knobs.executable("variable_ptms")


class TestShiftEvidence:
    """The observed-shift readout that tells the model which PTMs to compose."""

    def _ev(self, masses):
        from topdown_agent.runtime.experimentalist.ptm_evidence import summarize
        return summarize(masses)

    def test_matches_known_ptms(self):
        ev = self._ev([42.010565, 42.010565, 79.966331])
        assert ev.matched["acetyl"] == 2
        assert ev.matched["phospho"] == 1

    def test_near_zero_shifts_are_calibration_not_modification(self):
        ev = self._ev([0.011, 0.04, -0.02, 42.010565])
        assert ev.near_zero == 3
        assert ev.explained == 1

    def test_equal_mass_ptms_are_reported_as_joint_candidates(self):
        """+42.0106 is acetyl or N-term acetyl; position alone separates them."""
        ev = self._ev([42.010565])
        assert ev.explained == 1
        assert {"acetyl", "nterm_acetyl"} <= set(ev.matched)

    def test_acetyl_and_trimethyl_stay_distinguishable(self):
        """Both near-isobaric entries fit the 0.05 Da window; nearest neighbor stays first."""
        from topdown_agent.runtime.experimentalist.ptm_evidence import recommend

        ev = self._ev([42.04695] * 3)
        assert {"trimethyl", "acetyl"} <= set(ev.matched)
        assert recommend(ev) == ["trimethyl", "acetyl"]

    def test_recurring_unexplained_masses_are_surfaced(self):
        ev = self._ev([-87.032] * 4 + [123.456])
        top = dict(ev.unexplained_top)
        assert any(abs(m + 87.032) < 0.05 for m in top)

    def test_recommendation_needs_repeated_evidence(self):
        """One hit is noise; a recommendation must not rest on it."""
        from topdown_agent.runtime.experimentalist.ptm_evidence import recommend
        assert recommend(self._ev([42.010565])) == []
        assert "acetyl" in recommend(self._ev([42.010565] * 5))

    def test_no_evidence_yields_no_recommendation(self):
        """The chicken-sperm samples matched nothing; that must stay empty."""
        from topdown_agent.runtime.experimentalist.ptm_evidence import recommend
        assert recommend(self._ev([-263.318, 176.2515, -145.0732])) == []

    def test_parses_the_toppic_column(self):
        from topdown_agent.runtime.experimentalist.ptm_evidence import parse_shift_column
        assert parse_shift_column("+140.9008:[3]") == [140.9008]
        assert parse_shift_column("-1.0494:[1-3];-39.0074:[12-16]") == [-1.0494, -39.0074]
        assert parse_shift_column("") == []

    def test_histone_evidence_reproduces_the_benchmark_reading(self):
        """The methylation family is what the SW480 histone sample actually showed."""
        from topdown_agent.runtime.experimentalist.ptm_evidence import recommend
        masses = [14.01565] * 17 + [28.0313] * 19 + [15.994915] * 23
        rec = recommend(self._ev(masses))
        assert {"methyl", "dimethyl", "oxidation"} <= set(rec)
