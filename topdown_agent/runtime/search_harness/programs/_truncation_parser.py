"""Confined proteoform/PrSM truncation boundary, motif, and lineage parser."""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from topdown_agent.runtime.ptm_format import AMINO_ACIDS

from ..contracts import EvidenceRecord
from ..protocols import ParsedResult
from ._tsv_io import parse_optional_int, read_tsv_table, row_passes_cutoff, stable_row_key

_PROTEOFORM_TYPES = ("COMPLETE", "PREFIX", "SUFFIX", "INTERNAL")
_NTERM_FORMS = ("NONE", "NME", "NME_ACETYLATION", "M_ACETYLATION")
_SIGNAL_WINDOW = (15, 35)
_BRACKET_RE = re.compile(r"\[[^\]]*\]")


def _core_sequence(proteoform: str) -> str:
    # Strip modification brackets and localization parentheses first so decimals
    # inside mass shifts (e.g. [+97.0576]) are never mistaken for flanking dots.
    cleaned = _BRACKET_RE.sub("", proteoform.strip()).replace("(", "").replace(")", "")
    if "." in cleaned:
        parts = cleaned.split(".")
        if len(parts) >= 3:
            cleaned = "".join(parts[1:-1])
        elif len(parts) == 2:
            cleaned = parts[1] if len(parts[0]) <= 1 else parts[0]
    return "".join(c for c in cleaned.upper() if c in AMINO_ACIDS)


def _classify_truncation(row: Mapping[str, str], nterm_form: str, first_res: int | None) -> str:
    prev_aa = (row.get("Previous amino acid") or "").strip().upper()
    next_aa = (row.get("Next amino acid") or "").strip().upper()
    if prev_aa and next_aa:
        n_intact = prev_aa == "-" or (
            nterm_form in {"NME", "NME_ACETYLATION"} and first_res == 2 and prev_aa == "M"
        )
        c_intact = next_aa == "-"
        if n_intact and c_intact:
            return "COMPLETE"
        if n_intact:
            return "PREFIX"
        return "SUFFIX" if c_intact else "INTERNAL"
    explicit = (row.get("Proteoform type") or "").strip().upper()
    return explicit if explicit in _PROTEOFORM_TYPES else "UNKNOWN"


@dataclass
class _TruncationAccumulator:
    """Mutable per-table accumulator for truncation categories, motifs, and protein lineages."""

    pass_keys: list[str] = field(default_factory=list)
    truncated_keys: list[str] = field(default_factory=list)
    cleavage_keys: set[str] = field(default_factory=set)
    categories: Counter[str] = field(default_factory=Counter)
    nterm_forms: Counter[str] = field(default_factory=Counter)
    motifs: Counter[str] = field(default_factory=Counter)
    motif_termini: dict[str, set[str]] = field(default_factory=dict)
    n_hotspots: Counter[int] = field(default_factory=Counter)
    c_hotspots: Counter[int] = field(default_factory=Counter)
    signal_hits: int = 0
    lineages: dict[str, Counter[tuple[int, int, str]]] = field(default_factory=dict)

    def record_row(self, row: Mapping[str, str], idx: int) -> None:
        rkey = stable_row_key(row, idx)
        self.pass_keys.append(rkey)
        acc = (row.get("Protein accession") or "").strip() or "UNKNOWN"
        nterm = (row.get("Protein N-terminal form") or row.get("N-terminal form") or "").strip() or "NONE"
        first_res = parse_optional_int(row.get("First residue"))
        last_res = parse_optional_int(row.get("Last residue"))
        category = _classify_truncation(row, nterm, first_res)
        self.categories[category] += 1
        self.nterm_forms[nterm] += 1
        if category in ("PREFIX", "SUFFIX", "INTERNAL"):
            self.truncated_keys.append(rkey)
        if first_res is not None and last_res is not None and first_res > 0 and last_res >= first_res:
            self.lineages.setdefault(acc, Counter())[(first_res, last_res, category)] += 1
        self._record_cleavages(row, acc, category, first_res, last_res)

    def _record_cleavages(
        self,
        row: Mapping[str, str],
        acc: str,
        category: str,
        first_res: int | None,
        last_res: int | None,
    ) -> None:
        seq = _core_sequence(row.get("Proteoform") or "")
        prev_aa = (row.get("Previous amino acid") or "").strip().upper()
        next_aa = (row.get("Next amino acid") or "").strip().upper()
        if category in ("SUFFIX", "INTERNAL") and prev_aa in AMINO_ACIDS and seq:
            motif = f"{prev_aa}/{seq[0]}"
            self.motifs[motif] += 1
            self.motif_termini.setdefault(motif, set()).add("N")
            if first_res is not None and first_res > 0:
                self.n_hotspots[first_res] += 1
                self.cleavage_keys.add(f"N:{acc}:{first_res}:{motif}")
                if _SIGNAL_WINDOW[0] <= first_res <= _SIGNAL_WINDOW[1]:
                    self.signal_hits += 1
        if category in ("PREFIX", "INTERNAL") and next_aa in AMINO_ACIDS and seq:
            motif = f"{seq[-1]}/{next_aa}"
            self.motifs[motif] += 1
            self.motif_termini.setdefault(motif, set()).add("C")
            if last_res is not None and last_res > 0:
                self.c_hotspots[last_res] += 1
                self.cleavage_keys.add(f"C:{acc}:{last_res}:{motif}")


def _build_profile_evidence(
    acc: _TruncationAccumulator,
    metrics: Mapping[str, float],
    source_trial_id: str,
    artifact_rel: str,
    conf: float,
) -> EvidenceRecord:
    nterm_dist = {k: acc.nterm_forms.get(k, 0) for k in _NTERM_FORMS}
    for k, v in acc.nterm_forms.items():
        nterm_dist.setdefault(k, v)
    return EvidenceRecord(
        evidence_id=f"{source_trial_id}:truncation_profile",
        kind="truncation_profile",
        source_trial_id=source_trial_id,
        payload={
            "proteoform_pass_count": len(acc.pass_keys),
            "truncated_proteoform_count": len(acc.truncated_keys),
            "category_counts": {c: acc.categories.get(c, 0) for c in _PROTEOFORM_TYPES},
            "category_ratios": {c: float(metrics[f"{c.lower()}_ratio"]) for c in _PROTEOFORM_TYPES},
            "nterm_form_distribution": nterm_dist,
            "signal_peptide_hotspot_count": acc.signal_hits,
        },
        confidence=conf,
        artifact_rel=artifact_rel,
    )


def _build_motif_evidence(
    acc: _TruncationAccumulator,
    source_trial_id: str,
    artifact_rel: str,
    conf: float,
) -> EvidenceRecord:
    top_motifs = [
        {
            "motif": motif,
            "p1": motif.split("/")[0],
            "p1_prime": motif.split("/")[1],
            "count": count,
            "termini": sorted(acc.motif_termini.get(motif, ())),
        }
        for motif, count in sorted(acc.motifs.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    ]
    n_hotspots = [
        {"position": pos, "count": cnt, "in_signal_peptide_window": _SIGNAL_WINDOW[0] <= pos <= _SIGNAL_WINDOW[1]}
        for pos, cnt in sorted(acc.n_hotspots.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
    ]
    c_hotspots = [
        {"position": pos, "count": cnt}
        for pos, cnt in sorted(acc.c_hotspots.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
    ]
    return EvidenceRecord(
        evidence_id=f"{source_trial_id}:cleavage_motif",
        kind="cleavage_motif",
        source_trial_id=source_trial_id,
        payload={
            "top_p1_p1prime": top_motifs,
            "n_term_hotspots": n_hotspots,
            "c_term_hotspots": c_hotspots,
            "total_cleavage_events": int(sum(acc.motifs.values())),
        },
        confidence=conf if acc.motifs else 0.5,
        artifact_rel=artifact_rel,
    )


def _build_lineage_evidence(
    acc: _TruncationAccumulator,
    source_trial_id: str,
    artifact_rel: str,
    conf: float,
) -> list[EvidenceRecord]:
    records: list[EvidenceRecord] = []
    ordered_proteins = sorted(acc.lineages.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:50]
    for protein, interval_counts in ordered_proteins:
        intervals = [
            {"first": first, "last": last, "category": cat, "count": cnt}
            for (first, last, cat), cnt in sorted(interval_counts.items())
        ]
        cat_counts: Counter[str] = Counter()
        for (_f, _l, cat), cnt in interval_counts.items():
            cat_counts[cat] += cnt
        records.append(
            EvidenceRecord(
                evidence_id=f"{source_trial_id}:lineage:{protein}",
                kind="protein_truncation_lineage",
                source_trial_id=source_trial_id,
                payload={
                    "accession": protein,
                    "form_count": len(intervals),
                    "total_observations": int(sum(interval_counts.values())),
                    "intervals": intervals,
                    "categories": dict(cat_counts),
                },
                confidence=conf,
                artifact_rel=artifact_rel,
            )
        )
    return records


class TruncationEvidenceParser:
    """Confined ResultParser extracting proteoform truncation categories, motifs, and lineages."""

    def parse(self, artifact_path: Path, *, context: Mapping[str, Any] | None = None) -> ParsedResult:
        ctx = context or {}
        root = Path(ctx["root"]) if ctx.get("root") is not None else None
        anchor = ctx.get("anchor")
        source_trial_id = str(ctx.get("source_trial_id") or "pending")
        artifact_rel = str(ctx.get("artifact_rel") or artifact_path.name)
        table = read_tsv_table(artifact_path, root=root, anchor=anchor)

        acc = _TruncationAccumulator()
        for idx, row in enumerate(table.rows):
            if row_passes_cutoff(row, table.cutoff_type, table.cutoff_value):
                acc.record_row(row, idx)

        total = len(acc.pass_keys)
        metrics: dict[str, float] = {
            "proteoform_pass_count": float(total),
            "truncated_proteoform_count": float(len(acc.truncated_keys)),
            "cleavage_site_count": float(len(acc.cleavage_keys)),
            "signal_peptide_hotspot_count": float(acc.signal_hits),
            "proteins_with_lineage_count": float(len(acc.lineages)),
        }
        for cat in _PROTEOFORM_TYPES:
            cnt = acc.categories.get(cat, 0)
            metrics[f"{cat.lower()}_count"] = float(cnt)
            metrics[f"{cat.lower()}_ratio"] = round(cnt / total, 6) if total > 0 else 0.0

        conf = 0.95 if total > 0 else 0.5
        evidence = (
            _build_profile_evidence(acc, metrics, source_trial_id, artifact_rel, conf),
            _build_motif_evidence(acc, source_trial_id, artifact_rel, conf),
            *_build_lineage_evidence(acc, source_trial_id, artifact_rel, conf),
        )
        paired_keys = {
            "proteoform_pass_count": tuple(acc.pass_keys),
            "truncated_proteoform_count": tuple(acc.truncated_keys),
            "cleavage_site_count": tuple(sorted(acc.cleavage_keys)),
        }
        return ParsedResult(
            metrics=metrics,
            paired_keys=paired_keys,
            evidence=evidence,
            raw={"unique_proteins": len(acc.lineages)},
        )
