"""UniProt PTM-prior snapshot (FR-9): build once, read snapshot, reproducible."""
from __future__ import annotations

from topdown_agent.runtime.experimentalist.ptm_prior import PtmPriorSnapshot


def _fake_search(query):
    # Mimics UniProt search response with ft_mod_res annotations.
    return {"results": [
        {"accession": "P1", "features": [{"type": "Modified residue", "description": "Phosphoserine"}]},
        {"accession": "P2", "features": [{"type": "Modified residue", "description": "N6-acetyllysine"}]},
    ]}


def test_build_extracts_ptm_keywords_and_writes_snapshot(tmp_path):
    snap_path = tmp_path / "uniprot_ptm_prior.json"
    snap = PtmPriorSnapshot.build(query="organism_id:9606", snapshot_path=snap_path,
                                  search_fn=_fake_search)
    assert snap_path.exists()
    assert snap.known_ptms() == ["acetyl", "phospho"]


def test_snapshot_is_reproducible_via_load(tmp_path):
    snap_path = tmp_path / "uniprot_ptm_prior.json"
    PtmPriorSnapshot.build(query="q", snapshot_path=snap_path, search_fn=_fake_search)

    # A "later" read uses the on-disk snapshot, not the live API.
    def _boom(query):
        raise AssertionError("must not hit live API on load")

    reloaded = PtmPriorSnapshot.load(snap_path)
    assert reloaded.known_ptms() == ["acetyl", "phospho"]


def test_empty_results_yield_no_ptms(tmp_path):
    snap = PtmPriorSnapshot.build(
        query="q", snapshot_path=tmp_path / "s.json",
        search_fn=lambda q: {"results": []},
    )
    assert snap.known_ptms() == []


def test_build_extracts_methylation_family_and_ranks_by_frequency(tmp_path):
    def _histone_search(_query):
        return {"results": [
            {"accession": "P68431", "features": [
                {"type": "Modified residue", "description": "N6-acetyllysine"},
                {"type": "Modified residue", "description": "N6-methyllysine"},
                {"type": "Modified residue", "description": "N6,N6-dimethyllysine"},
                {"type": "Modified residue", "description": "N6,N6,N6-trimethyllysine"},
            ]},
            {"accession": "P62805", "features": [
                {"type": "Modified residue", "description": "N6-acetyllysine"},
                {"type": "Modified residue", "description": "N6,N6-dimethyllysine"},
                {"type": "Modified residue", "description": "N6-methyllysine"},
            ]},
            {"accession": "P0C0S8", "features": [
                {"type": "Modified residue", "description": "N6-acetyllysine"},
                {"type": "Modified residue", "description": "Phosphoserine"},
            ]},
        ]}

    snap = PtmPriorSnapshot.build(
        query="q", snapshot_path=tmp_path / "histone_prior.json",
        search_fn=_histone_search,
    )
    # acetyl appears in 3 records, dimethyl & methyl in 2 each, phospho & trimethyl in 1 each.
    assert snap.known_ptms()[:3] == ["acetyl", "dimethyl", "methyl"]
    assert "trimethyl" in snap.known_ptms()
    assert snap.variable_ptm_ids(max_candidates=3) == ["acetyl", "dimethyl", "methyl"]


def test_build_for_fasta_extracts_uniprot_accessions_and_builds_snapshot(tmp_path):
    fasta = tmp_path / "db.fasta"
    fasta.write_text(
        ">sp|P68431|H31_HUMAN Histone H3.1\nMARTKQTARK\n"
        ">tr|Q99999|TEST_HUMAN Test protein\nMAAAAA\n"
        ">CUSTOM_NON_UNIPROT\nMTTTTT\n",
        encoding="utf-8",
    )
    seen_queries: list[str] = []

    def _capture(query: str):
        seen_queries.append(query)
        return _fake_search(query)

    snap = PtmPriorSnapshot.build_for_fasta(
        fasta_path=fasta,
        snapshot_path=tmp_path / "uniprot_ptm_prior.json",
        search_fn=_capture,
    )
    assert len(seen_queries) == 1
    assert "accession:P68431" in seen_queries[0]
    assert "accession:Q99999" in seen_queries[0]
    assert snap.known_ptms() == ["acetyl", "phospho"]


def test_load_rejects_malformed_snapshot_and_fasta_limit_zero(tmp_path):
    import pytest

    from topdown_agent.runtime.experimentalist.ptm_prior import fasta_accessions

    fasta = tmp_path / "db.fasta"
    fasta.write_text(">sp|P68431|H31_HUMAN\nMARTK\n", encoding="utf-8")
    assert fasta_accessions(fasta, limit=0) == []

    bad_list = tmp_path / "bad_list.json"
    bad_list.write_text('["acetyl"]', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        PtmPriorSnapshot.load(bad_list)

    bad_kw = tmp_path / "bad_kw.json"
    bad_kw.write_text('{"ptm_keywords": "acetyl"}', encoding="utf-8")
    with pytest.raises(ValueError, match="list of strings"):
        PtmPriorSnapshot.load(bad_kw)
