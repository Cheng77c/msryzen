"""Shift evidence must accumulate over a run and state its own conclusion.

Observed mid-run: a cycle reported 52 shifts, of which the dictionary explained
oxidation×2, methyl×2, phospho×1, deamidation×1 — none reaching the three-hit bar,
so `recommend` correctly returned nothing. The model then composed
`deamidation+phospho+methyl` from those raw counts anyway and scored below the
run's best. Two things were wrong: the readout listed sub-threshold hits as if
they were candidates, and each cycle started counting from zero, so on a per-cycle
basis nothing could ever reach the bar. Pooled across the same sample's cycles the
counts are an order of magnitude larger and the recommendation is real.
"""
from __future__ import annotations

from topdown_agent.runtime.experimentalist import ptm_evidence as pe


class TestReadoutStatesItsConclusion:
    def test_sub_threshold_hits_are_marked_insufficient(self):
        text = pe.summarize([42.010565, 79.966331]).as_prompt_block()
        assert "证据不足" in text
        assert "不要据此组合" in text

    def test_a_real_recommendation_is_stated_outright(self):
        text = pe.summarize([15.994915] * 6 + [14.01565] * 5).as_prompt_block()
        assert "建议组合" in text
        assert "oxidation" in text

    def test_no_matches_still_says_so(self):
        assert "不在当前词典覆盖范围" in pe.summarize([-263.318] * 4).as_prompt_block()


class TestAccumulation:
    def test_merging_two_cycles_reaches_the_bar(self):
        """Two cycles of two hits each clear a bar neither reaches alone."""
        a = pe.summarize([42.010565, 42.010565])
        b = pe.summarize([42.010565, 42.010565])
        assert pe.recommend(a) == [] and pe.recommend(b) == []
        assert "acetyl" in pe.recommend(pe.merge(a, b))

    def test_merge_sums_every_field(self):
        m = pe.merge(pe.summarize([15.994915, 0.01]), pe.summarize([15.994915]))
        assert m.total == 3
        assert m.matched["oxidation"] == 2
        assert m.near_zero == 1

    def test_merge_of_nothing_is_empty(self):
        assert pe.merge().total == 0
