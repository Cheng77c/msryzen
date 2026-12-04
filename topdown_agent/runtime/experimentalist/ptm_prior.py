"""UniProt PTM-prior snapshot (FR-9).

At run start, query UniProt ONCE for the target organism/proteins' known PTM
annotations (ft_mod_res / cc_ptm / ...), and snapshot the result to disk. The
Design stage reads the snapshot — never the live API — so a sweep is
reproducible (NFR-3): re-running the same run uses the same prior.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

_PTM_FIELDS = ["accession", "ft_mod_res", "cc_ptm", "ft_carbohyd", "ft_lipid"]
_FASTA_UNIPROT_RE = re.compile(r"^>(?:sp|tr)\|([A-Z0-9][A-Z0-9_-]{3,14})\|")
# Bottom-up tryptic ubiquitination/SUMOylation remnants (GlyGly) do not represent intact proteoforms.
_TRYPTIC_REMNANT_PTMS = frozenset({"ubiquitin", "sumo"})

# UniProt mod-res / PTM free-text substrings → canonical keyword.
_KEYWORD_MAP = {
    "phospho": "phospho", "acetyl": "acetyl", "methyl": "methyl",
    "dimethyl": "dimethyl", "trimethyl": "trimethyl",
    "glygly": "ubiquitin", "ubiquitin": "ubiquitin", "sumo": "sumo",
    "oxid": "oxidation", "deamid": "deamidation", "formyl": "formyl",
    "hydroxy": "hydroxylation", "glycos": "glycosylation", "carbohyd": "glycosylation",
    "myristoyl": "lipidation", "palmitoyl": "lipidation",
    "succinyl": "succinyl", "crotonyl": "crotonyl",
}


def _default_search(query: str) -> dict[str, Any]:
    from topdown_agent.uniprot.service import search_proteins
    return search_proteins(query, fields=_PTM_FIELDS, limit=50)


def _extract_ptm_keywords(records: list) -> list[str]:
    """Scan serialized records for known PTM keywords ranked by record frequency."""
    counts: Counter[str] = Counter()
    for rec in records:
        blob = json.dumps(rec, default=str).lower()
        seen = {kw for sub, kw in _KEYWORD_MAP.items() if sub in blob}
        counts.update(seen)
    return [kw for kw, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def _collect_accessions(fh: Any, *, limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for line in fh:
        if not line.startswith(">"):
            continue
        match = _FASTA_UNIPROT_RE.match(line)
        if not match:
            continue
        acc = match.group(1)
        if acc in seen:
            continue
        seen.add(acc)
        out.append(acc)
        if len(out) >= limit:
            break
    return out


def fasta_accessions(fasta_path: Path, *, limit: int = 50) -> list[str]:
    """Extract up to *limit* unique UniProt accessions from ``>sp|ACC|`` / ``>tr|ACC|`` FASTA headers."""
    if limit <= 0:
        return []
    with Path(fasta_path).open("r", encoding="utf-8", errors="replace") as fh:
        return _collect_accessions(fh, limit=limit)


class PtmPriorSnapshot:
    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        self.path = Path(path)
        self._data = data

    @classmethod
    def build(
        cls, *, query: str, snapshot_path: Path,
        search_fn: Callable[[str], dict] | None = None,
    ) -> PtmPriorSnapshot:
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
    def build_for_fasta(
        cls,
        *,
        fasta_path: Path,
        snapshot_path: Path,
        limit: int = 50,
        search_fn: Callable[[str], dict] | None = None,
    ) -> PtmPriorSnapshot:
        """Query UniProt once for UniProt accessions in *fasta_path* and write the snapshot."""
        accs = fasta_accessions(fasta_path, limit=limit)
        if not accs:
            return cls.build(query="", snapshot_path=snapshot_path, search_fn=lambda _q: {"results": []})
        query = " OR ".join(f"accession:{acc}" for acc in accs)
        return cls.build(query=query, snapshot_path=snapshot_path, search_fn=search_fn)

    @classmethod
    def load(cls, snapshot_path: Path) -> PtmPriorSnapshot:
        p = Path(snapshot_path)
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"PTM prior snapshot must be a JSON object, got {type(data).__name__}")
        raw_kw = data.get("ptm_keywords", [])
        if not isinstance(raw_kw, list) or not all(isinstance(x, str) for x in raw_kw):
            raise ValueError("PTM prior snapshot 'ptm_keywords' must be a list of strings")
        return cls(p, data)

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
        raw = self._data.get("ptm_keywords")
        if not isinstance(raw, list):
            return []
        return [x for x in raw if isinstance(x, str)]

    def variable_ptm_ids(self, max_candidates: int = 3) -> list[str]:
        """Map UniProt prior keywords onto intact-proteoform dictionary PTM identifiers."""
        from topdown_agent.runtime.experimentalist.ptm_protocol import load_dictionary

        atomic = load_dictionary()["atomic_ptms"]
        return [
            kw for kw in self.known_ptms()
            if kw in atomic and kw not in _TRYPTIC_REMNANT_PTMS
        ][:max_candidates]


__all__ = ["PtmPriorSnapshot", "fasta_accessions"]
