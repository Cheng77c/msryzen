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
