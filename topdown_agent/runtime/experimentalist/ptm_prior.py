"""UniProt PTM-prior snapshot (FR-9).

At run start, query UniProt ONCE for the target organism/proteins' known PTM
annotations (ft_mod_res / cc_ptm / ...), and snapshot the result to disk. The
Design stage reads the snapshot — never the live API — so a sweep is
reproducible (NFR-3): re-running the same run uses the same prior.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

_PTM_FIELDS = ["accession", "ft_mod_res", "cc_ptm", "ft_carbohyd", "ft_lipid"]

# UniProt mod-res / PTM free-text substrings → canonical keyword.
_KEYWORD_MAP = {
    "phospho": "phospho", "acetyl": "acetyl", "methyl": "methyl",
    "glygly": "ubiquitin", "ubiquitin": "ubiquitin", "sumo": "sumo",
    "hydroxy": "hydroxylation", "glycos": "glycosylation", "carbohyd": "glycosylation",
    "myristoyl": "lipidation", "palmitoyl": "lipidation",
    "succinyl": "succinyl", "crotonyl": "crotonyl",
}


def _default_search(query: str) -> dict[str, Any]:
    from topdown_agent.uniprot.service import search_proteins
    return search_proteins(query, fields=_PTM_FIELDS, limit=50)


def _extract_ptm_keywords(records: list) -> list[str]:
    """Scan serialized records for known PTM keywords (shape-agnostic)."""
    blob = json.dumps(records, default=str).lower()
    return sorted({kw for sub, kw in _KEYWORD_MAP.items() if sub in blob})


class PtmPriorSnapshot:
    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        self.path = Path(path)
        self._data = data

    @classmethod
    def build(
        cls, *, query: str, snapshot_path: Path,
        search_fn: Callable[[str], dict] | None = None,
    ) -> "PtmPriorSnapshot":
        """Query UniProt once and write the snapshot. ``search_fn`` is injectable
        for tests; defaults to the live ``search_proteins``."""
        resp = (search_fn or _default_search)(query)
        records = resp.get("results", []) if isinstance(resp, dict) else (resp or [])
        if not isinstance(records, list):
            records = [records]
        data = {
            "query": query,
            "ptm_keywords": _extract_ptm_keywords(records),
            "n_records": len(records),
        }
        snapshot_path = Path(snapshot_path)
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        return cls(snapshot_path, data)

    @classmethod
    def load(cls, snapshot_path: Path) -> "PtmPriorSnapshot":
        p = Path(snapshot_path)
        return cls(p, json.loads(p.read_text(encoding="utf-8")))

    @classmethod
    def load_if_present(cls, run_root: Path) -> PtmPriorSnapshot | None:
        """Read ``uniprot_ptm_prior.json`` beneath *run_root* without any network call."""
        from topdown_agent.runtime import run_io
        from topdown_agent.service import beneath_io

        root = Path(run_root)
        try:
            text = run_io.read_text_beneath(root, "uniprot_ptm_prior.json")
            data = json.loads(text)
        except (FileNotFoundError, beneath_io.BeneathPathError, OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        return cls(root / "uniprot_ptm_prior.json", data)

    def known_ptms(self) -> list[str]:
        return list(self._data.get("ptm_keywords", []))

    def variable_ptm_ids(self, max_candidates: int = 3) -> list[str]:
        """Map UniProt prior keywords onto dictionary PTM identifiers."""
        from topdown_agent.runtime.experimentalist.ptm_protocol import load_dictionary

        atomic = load_dictionary()["atomic_ptms"]
        return [kw for kw in self.known_ptms() if kw in atomic][:max_candidates]


__all__ = ["PtmPriorSnapshot"]
