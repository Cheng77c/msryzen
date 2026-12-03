"""Unit tests for blind PTM-discovery analyzer."""
from __future__ import annotations

from topdown_agent.analysis.ptm_discovery import (
    extract_shifts,
    match_known,
)


class TestExtractShifts:
    def test_numeric_shift(self):
        assert extract_shifts("M.PE(PAK)[+42.0106]SAPA.Y") == [42.0106]

    def test_negative_shift(self):
        assert extract_shifts(".(M)[-17.0265]PEP.S") == [-17.0265]

    def test_named_mod_mapped_to_mass(self):
        assert extract_shifts("M.PE(K)[Acetyl]SA.Y") == [42.010565]

    def test_multimod_token_expands(self):
        # "[Methyl;Methyl]" -> two methyl masses
        assert extract_shifts("A.(BC)[Methyl;Methyl].D") == [14.01565, 14.01565]

    def test_unknown_named_mod_ignored(self):
        assert extract_shifts("A.(B)[SomeWeirdMod].C") == []

    def test_multiple_brackets(self):
        out = extract_shifts("M.(A)[+42.0106]BC(D)[+79.9663]E.Y")
        assert out == [42.0106, 79.9663]


class TestMatchKnown:
    def test_acetyl_vs_trimethyl_resolved_by_tol(self):
        # 42.0106 (Acetyl) and 42.0470 (Trimethyl) are 0.036 Da apart;
        # ±0.02 tol must keep them distinct.
        rec, _ = match_known([42.0106, 42.0470], tol=0.02)
        assert rec == {"Acetyl": 1, "Trimethyl": 1}

    def test_recovers_core_histone_ptms(self):
        shifts = [42.011, 14.016, 79.966, 28.031, 15.995]
        rec, unmatched = match_known(shifts, tol=0.02)
        assert rec["Acetyl"] == 1
        assert rec["Methyl"] == 1
        assert rec["Phospho"] == 1
        assert rec["Dimethyl"] == 1
        assert rec["Oxidation"] == 1
        assert unmatched == []

    def test_novel_shift_goes_to_unmatched(self):
        rec, unmatched = match_known([42.0106, 199.05, 199.07], tol=0.02)
        assert rec == {"Acetyl": 1}
        # two ~199 shifts bin together as a candidate novel peak
        assert unmatched and unmatched[0][0] == 199.1 and unmatched[0][1] == 2

    def test_out_of_tolerance_not_matched(self):
        # 42.10 is 0.09 Da from Acetyl — beyond tol
        rec, unmatched = match_known([42.10], tol=0.02)
        assert rec == {}
        assert unmatched[0][1] == 1
