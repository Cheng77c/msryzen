"""Open-search: Unimod lookup + cross-cycle candidate-novel accumulation (FR-6)."""
from __future__ import annotations

from topdown_agent.analysis.ptm_discovery import (
    DiscoveryReport, OpenSearchAccumulator, UnimodTable,
)


class TestUnimodTable:
    def test_default_table_matches_known(self):
        ut = UnimodTable()
        assert ut.match(79.966331) == "Phospho"
        assert ut.match(199.1) is None        # novel mass, not in default table

    def test_custom_table_widens_coverage(self):
        ut = UnimodTable({"CustomMod": 199.1})
        assert ut.match(199.1) == "CustomMod"


class TestOpenSearchAccumulator:
    def test_accumulates_recovered_and_surfaces_candidates(self):
        acc = OpenSearchAccumulator()
        acc.add_report(DiscoveryReport(recovered={"Phospho": 3}, unmatched_peaks=[(199.1, 2)]))
        acc.add_report(DiscoveryReport(recovered={"Phospho": 1}, unmatched_peaks=[(199.1, 1), (250.3, 1)]))
        rep = acc.report(min_support=2)
        assert rep["recovered"]["Phospho"] == 4
        # 199.1 has cumulative support 3 (>=2) and is unmatched → candidate
        assert (199.1, 3) in rep["candidate_modifications"]
        # 250.3 support 1 (<2) → excluded
        assert all(m != 250.3 for m, _ in rep["candidate_modifications"])

    def test_wider_unimod_explains_away_candidate(self):
        acc = OpenSearchAccumulator()
        acc.add_report(DiscoveryReport(recovered={}, unmatched_peaks=[(199.1, 5)]))
        # With a Unimod table that knows 199.1, it is no longer "novel".
        rep = acc.report(min_support=2, unimod=UnimodTable({"Known199": 199.1}))
        assert rep["candidate_modifications"] == []
