"""Tests for ``topdown_agent.runtime.ptm_loader``.

Covers:
- dictionary loads cleanly
- mass reverse lookup: tolerance window, residue filter, n_term filter,
  empty results, ambiguity coverage
- scenario protocol suggestion: known scenarios, mod_file format, unknown
  scenario raises
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.runtime import ptm_loader as pl


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    pl.reset_cache_for_tests()
    yield
    pl.reset_cache_for_tests()


# ── Dictionary loading ────────────────────────────────────────────────────────

def test_load_dictionary_default_path_works() -> None:
    data = pl.load_dictionary()
    assert "ptms" in data and "scenarios" in data
    assert len(data["ptms"]) >= 15
    assert len(data["scenarios"]) == 6


def test_load_dictionary_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(pl.DictionaryBroken):
        pl.load_dictionary(path=tmp_path / "nope.json")


def test_load_dictionary_malformed_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid", encoding="utf-8")
    with pytest.raises(pl.DictionaryBroken):
        pl.load_dictionary(path=bad)


def test_load_dictionary_missing_required_keys_raises(tmp_path: Path) -> None:
    bad = tmp_path / "incomplete.json"
    bad.write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    with pytest.raises(pl.DictionaryBroken):
        pl.load_dictionary(path=bad)


# ── Mass-shift reverse lookup ─────────────────────────────────────────────────

def test_lookup_phospho_exact_match() -> None:
    candidates = pl.lookup_by_mass(79.9663, tolerance_ppm=5)
    assert len(candidates) == 1
    assert candidates[0].id == "phospho_STY"
    assert abs(candidates[0].ppm_offset) < 1


def test_lookup_disulfide_negative_mass() -> None:
    candidates = pl.lookup_by_mass(-2.0157, tolerance_ppm=5)
    assert any(c.id == "disulfide" for c in candidates)


def test_lookup_42_finds_both_acetyl_variants_at_10ppm() -> None:
    # +42.0106 matches acetyl_nterm and acetyl_K at ≤10 ppm; trimethyl_K
    # is +42.0470 — that's ~867 ppm away and intentionally excluded.
    candidates = pl.lookup_by_mass(42.0106, tolerance_ppm=10)
    ids = {c.id for c in candidates}
    assert "acetyl_nterm" in ids
    assert "acetyl_K" in ids
    assert "trimethyl_K" not in ids


def test_lookup_42_residue_K_excludes_nterm() -> None:
    candidates = pl.lookup_by_mass(42.0106, tolerance_ppm=10, residue="K")
    ids = {c.id for c in candidates}
    assert "acetyl_K" in ids
    assert "acetyl_nterm" not in ids


def test_lookup_42_n_term_only_keeps_nterm() -> None:
    candidates = pl.lookup_by_mass(42.0106, tolerance_ppm=10, n_term=True)
    ids = {c.id for c in candidates}
    assert "acetyl_nterm" in ids
    assert "acetyl_K" not in ids


def test_lookup_no_match_returns_empty() -> None:
    candidates = pl.lookup_by_mass(999.999, tolerance_ppm=5)
    assert candidates == []


def test_lookup_invalid_tolerance_raises() -> None:
    with pytest.raises(pl.InvalidToleranceError):
        pl.lookup_by_mass(80.0, tolerance_ppm=0)
    with pytest.raises(pl.InvalidToleranceError):
        pl.lookup_by_mass(80.0, tolerance_ppm=-1)


def test_lookup_candidates_sorted_by_ppm_then_residue_match() -> None:
    # Around +14 we have methyl_K and methyl_R both at 14.0157. With no
    # residue filter, both should be returned; ppm offset is tied so
    # residue_match flag (False for both) doesn't reorder.
    candidates = pl.lookup_by_mass(14.0157, tolerance_ppm=5)
    ids = [c.id for c in candidates]
    assert {"methyl_K", "methyl_R"} <= set(ids)
    # ppm offsets within tolerance
    assert all(abs(c.ppm_offset) <= 5 for c in candidates)


def test_lookup_ambiguity_with_field_populated() -> None:
    candidates = pl.lookup_by_mass(42.0106, tolerance_ppm=10)
    nterm = next(c for c in candidates if c.id == "acetyl_nterm")
    assert "trimethyl_K" in nterm.ambiguity_with
    assert nterm.ambiguity_note  # non-empty


def test_lookup_phospho_residue_filter_match() -> None:
    candidates = pl.lookup_by_mass(79.9663, tolerance_ppm=5, residue="S")
    assert any(c.id == "phospho_STY" and c.residue_match for c in candidates)


def test_lookup_phospho_with_wrong_residue_excluded() -> None:
    # Residue 'K' should NOT match phospho_STY (specificity is S/T/Y).
    candidates = pl.lookup_by_mass(79.9663, tolerance_ppm=5, residue="K")
    assert all(c.id != "phospho_STY" for c in candidates)


# ── Scenario protocol suggester ───────────────────────────────────────────────

def test_suggest_histone_protocol() -> None:
    p = pl.suggest_protocol("histone")
    assert p.scenario == "histone"
    assert p.num_shift == 2
    assert p.fixed_mod is None  # histone not reduced/alkylated
    # Must contain K-acetyl + K-methyl trio + R-methyl pair
    assert "acetyl_K" in p.variable_ptm_ids
    assert "methyl_K" in p.variable_ptm_ids
    assert "dimethyl_K" in p.variable_ptm_ids
    assert "trimethyl_K" in p.variable_ptm_ids
    assert "methyl_R" in p.variable_ptm_ids
    # mod file should NOT contain carbamidomethyl
    assert "Carbamidomethyl" not in p.variable_ptm_file_content


def test_suggest_phospho_protocol() -> None:
    p = pl.suggest_protocol("phospho")
    assert p.num_shift == 2
    assert "phospho_STY" in p.variable_ptm_ids
    # The engine accepts one row with all equivalent residue sites.
    lines = p.variable_ptm_file_content.strip().split("\n")
    phospho_lines = [ln for ln in lines if "Phosphorylation" in ln]
    assert len(phospho_lines) == 1
    assert phospho_lines[0].split(",")[2:4] == ["STY", "any"]


def test_suggest_bacteria_protocol_minimal() -> None:
    p = pl.suggest_protocol("bacteria_archaea_standard")
    assert p.num_shift == 1
    assert p.fixed_mod == "C57"
    # Should be a minimal PTM list (just M oxidation)
    assert "oxidation_M" in p.variable_ptm_ids
    assert "phospho_STY" not in p.variable_ptm_ids


def test_suggest_antibody_protocol_includes_pyroglu_pair() -> None:
    p = pl.suggest_protocol("antibody_biopharma")
    assert "pyroGlu_Q" in p.variable_ptm_ids
    assert "pyroGlu_E" in p.variable_ptm_ids
    assert "deamidation" in p.variable_ptm_ids
    assert p.fixed_mod is None  # non-reducing


def test_suggest_eukaryote_includes_nterm_acetyl() -> None:
    p = pl.suggest_protocol("eukaryote_standard")
    assert "acetyl_nterm" in p.variable_ptm_ids
    assert "oxidation_M" in p.variable_ptm_ids
    # N-term acetyl line uses '*' residue token
    assert "*," in p.variable_ptm_file_content


def test_suggest_disease_state_protocol() -> None:
    p = pl.suggest_protocol("disease_state")
    assert "phospho_STY" in p.variable_ptm_ids
    assert "ubiquitin_GG" in p.variable_ptm_ids


def test_suggest_unknown_scenario_raises() -> None:
    with pytest.raises(pl.UnknownScenarioError) as ei:
        pl.suggest_protocol("nope")
    assert "allowed" in str(ei.value)


def test_suggest_all_scenarios_have_rationale_and_caveats() -> None:
    data = pl.load_dictionary()
    for scenario in data["scenarios"]:
        p = pl.suggest_protocol(scenario)
        assert p.rationale_cn, f"{scenario} missing rationale_cn"
        assert isinstance(p.caveats, list)
        assert len(p.caveats) >= 1, f"{scenario} has no caveats"


def test_mod_file_format_is_five_field_csv() -> None:
    """TopPIC 1.8.1 reads NAME,MASS,RESIDUES,POSITION,UNIMOD_ID."""
    p = pl.suggest_protocol("histone")
    for line in p.variable_ptm_file_content.strip().split("\n"):
        parts = line.split(",")
        assert len(parts) == 5, f"bad line: {line!r}"
        name, mass, residue, position, unimod_id = parts
        # mass should parse as float
        float(mass)
        assert name
        int(unimod_id)
        assert position in {"any", "N-term", "C-term"}
        assert residue == "*" or set(residue) <= set("ACDEFGHIKLMNPQRSTVWY")


def test_cache_invalidates_on_mtime_change(tmp_path: Path) -> None:
    """Loader must reload when the dictionary file's mtime changes."""
    p = tmp_path / "d.json"
    p.write_text(json.dumps({
        "ptms": [{"id": "x", "name_en": "X", "name_cn": "X",
                  "delta_mass": 10.0, "residue_specificity": ["K"],
                  "n_term_only": False, "common_in": [],
                  "ambiguity_with": [], "ambiguity_note": "",
                  "ms_role": "", "description_cn": ""}],
        "scenarios": {},
    }), encoding="utf-8")

    d1 = pl.load_dictionary(path=p)
    assert len(d1["ptms"]) == 1

    import os
    # bump mtime by writing again with different content
    p.write_text(json.dumps({"ptms": [], "scenarios": {}}), encoding="utf-8")
    os.utime(p, (p.stat().st_mtime + 1, p.stat().st_mtime + 1))

    d2 = pl.load_dictionary(path=p)
    assert len(d2["ptms"]) == 0
