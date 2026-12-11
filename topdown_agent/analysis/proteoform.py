"""Top-down ``*_toppic_proteoform.tsv`` quality analyzer (compact metrics)."""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from topdown_agent.analysis._profile import detect_ptm_mode_from_params
from topdown_agent.analysis._utils import format_percentile_summary, percentiles
from topdown_agent.analysis.axes import IDENTIFICATION, PROTEOFORM_CHARACTERIZATION
from topdown_agent.analysis.prsm import (
    _cutoff_constraint,
    _normalize_cutoff_type,
    _parse_toppic_header,
    _passes_toppic_cutoff,
    _safe_float,
)
from topdown_agent.analysis.schema import (
    ROLE_CONTEXT,
    ROLE_DERIVED,
    ROLE_OBJECTIVE,
    ROLE_QUALITY,
    AnalysisResult,
    QualityMetric,
)


def analyze_toppic_proteoforms(
    path: str,
    mzml_ms2_count: int | None = None,
    profile_override: str | None = None,
    top_proteins_limit: int = 5,
) -> AnalysisResult:
    """Parse a top-down proteoform_single TSV and emit compact metrics."""
    try:
        return _analyze(path, mzml_ms2_count, profile_override, top_proteins_limit)
    except Exception as exc:  # pragma: no cover — defensive surface
        return AnalysisResult(
            tool="",
            file_type="toppic_proteoform",
            profile={},
            error=str(exc),
        )


_PROTEOFORM_TYPES = ("COMPLETE", "PREFIX", "SUFFIX", "INTERNAL")
_NTERM_FORMS = (
    ("NONE", "nterm_form_none_count"),
    ("NME", "nterm_form_nme_count"),
    ("NME_ACETYLATION", "nterm_form_nme_acetylation_count"),
    ("M_ACETYLATION", "nterm_form_m_acetylation_count"),
)
_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_NUM_PCT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(%)?")


def _read_miscore_threshold(fh: Any, default: float = 0.15) -> float:
    """Scan proteoform TSV header for MIScore threshold and rewind the file cursor."""
    threshold = default
    for raw_line in fh:
        line = raw_line.rstrip("\n")
        if line.startswith("Data file name\t"):
            break
        key_raw, sep, val_raw = line.partition(":")
        if not sep:
            key_raw, sep, val_raw = line.partition("\t")
        if sep and key_raw.lstrip("# ").strip().lower() == "miscore threshold":
            parsed = _safe_float(val_raw.strip(), default)
            if 0.0 < parsed <= 1.0:
                threshold = parsed
    fh.seek(0)
    return threshold


def _row_nonneg_int(row: dict[str, str], *keys: str) -> int | None:
    """Parse the first present non-empty integer column from *row*."""
    for key in keys:
        if key not in row:
            continue
        raw = (row.get(key) or "").strip()
        try:
            return int(raw or "0")
        except ValueError:
            return None
    return None


def _classify_proteoform_type(row: dict[str, str], nterm_form: str) -> str:
    """Classify proteoform truncation from flanking amino acids per top-down table rules."""
    prev_aa = (row.get("Previous amino acid") or "").strip()
    next_aa = (row.get("Next amino acid") or "").strip()
    if prev_aa and next_aa:
        first_res = (row.get("First residue") or "").strip()
        n_intact = prev_aa == "-" or (
            nterm_form in {"NME", "NME_ACETYLATION"} and first_res == "2" and prev_aa == "M"
        )
        c_intact = next_aa == "-"
        if n_intact and c_intact:
            return "COMPLETE"
        if n_intact:
            return "PREFIX"
        return "SUFFIX" if c_intact else "INTERNAL"
    explicit = (row.get("Proteoform type") or "").strip().upper()
    return explicit if explicit in _PROTEOFORM_TYPES else "UNKNOWN"


def _parse_prob(token: str) -> float | None:
    """Extract normalized localization probability in [0, 1] from a token."""
    text = token.rsplit(":", 1)[-1].strip() if ":" in token else token.strip()
    match = _NUM_PCT_RE.fullmatch(text)
    if not match:
        return None
    val = float(match.group(1))
    return val / 100.0 if match.group(2) or val > 1.0 else val


def _group_passes(group_text: str, threshold: float) -> bool:
    scores = [p for tok in group_text.split(";") if (p := _parse_prob(tok)) is not None]
    return bool(scores) and max(scores) >= threshold


def _miscore_passes(raw: str, threshold: float) -> bool:
    """Return True if all modification groups in *raw* meet *threshold*."""
    text = raw.strip()
    if not text or text in {"-", "NA", "N/A"}:
        return False
    brackets = _BRACKET_RE.findall(text)
    if brackets:
        return all(_group_passes(group, threshold) for group in brackets)
    parts = [p.strip() for p in text.split(";") if p.strip()]
    return bool(parts) and all(_group_passes(part, threshold) for part in parts)


@dataclass(slots=True)
class _CharacterizationStats:
    """Accumulates truncation, N-terminal form, and MIScore counts for passing proteoforms."""

    ptype_counter: Counter[str] = field(default_factory=Counter)
    nterm_counter: Counter[str] = field(default_factory=Counter)
    mod_count: Counter[int] = field(default_factory=Counter)
    modified_pf: int = 0
    miscore_localized: int = 0

    def record(self, row: dict[str, str], miscore_threshold: float) -> None:
        nterm = (row.get("Protein N-terminal form") or "").strip() or "UNKNOWN"
        self.nterm_counter[nterm] += 1
        self.ptype_counter[_classify_proteoform_type(row, nterm)] += 1
        n_unexp = _row_nonneg_int(row, "# Unexpected modifications", "#unexpected modifications")
        n_var = _row_nonneg_int(row, "# Variable PTMs", "#variable PTMs") or 0
        if n_unexp is not None:
            self.mod_count[n_unexp] += 1
        miscore_raw = (row.get("MIScore") or "").strip()
        is_mod = (n_unexp or 0) + n_var > 0 or ("[" in miscore_raw and "]" in miscore_raw)
        if is_mod:
            self.modified_pf += 1
            unexp_text = (row.get("Unexpected modifications") or "").strip()
            has_no_unexp = (
                (n_unexp == 0 and unexp_text in {"", "-"})
                if n_unexp is not None
                else ("Unexpected modifications" in row and unexp_text in {"", "-"})
            )
            if has_no_unexp and _miscore_passes(miscore_raw, miscore_threshold):
                self.miscore_localized += 1


def _append_characterization_metrics(
    metrics: list[QualityMetric],
    stats: _CharacterizationStats,
    header_cols: list[str],
) -> None:
    """Emit truncation category, N-terminal form, and MIScore localization metrics."""
    if stats.nterm_counter:
        metrics.append(QualityMetric(
            "nterm_form_distribution",
            dict(stats.nterm_counter), "count", PROTEOFORM_CHARACTERIZATION,
            role=ROLE_CONTEXT,
        ))
        for form_name, metric_id in _NTERM_FORMS:
            metrics.append(QualityMetric(
                metric_id, stats.nterm_counter.get(form_name, 0),
                "count", PROTEOFORM_CHARACTERIZATION, role=ROLE_CONTEXT,
            ))
    has_trunc = (
        ("Previous amino acid" in header_cols and "Next amino acid" in header_cols)
        or any(k in _PROTEOFORM_TYPES for k in stats.ptype_counter)
    )
    if has_trunc:
        trunc_dist = {k: stats.ptype_counter[k] for k in _PROTEOFORM_TYPES if stats.ptype_counter[k]}
        metrics.append(QualityMetric(
            "proteoform_type_distribution",
            trunc_dist, "count", PROTEOFORM_CHARACTERIZATION,
            role=ROLE_CONTEXT,
        ))
        for ptype in _PROTEOFORM_TYPES:
            metrics.append(QualityMetric(
                f"proteoform_type_{ptype.lower()}_count",
                stats.ptype_counter.get(ptype, 0),
                "count", PROTEOFORM_CHARACTERIZATION, role=ROLE_CONTEXT,
            ))
    metrics.append(QualityMetric(
        "modified_proteoform_count", stats.modified_pf,
        "count", PROTEOFORM_CHARACTERIZATION, role=ROLE_CONTEXT,
    ))
    metrics.append(QualityMetric(
        "miscore_localized_proteoform_count", stats.miscore_localized,
        "count", PROTEOFORM_CHARACTERIZATION, role=ROLE_CONTEXT,
    ))


def _append_mod_ratio_metrics(metrics: list[QualityMetric], mod_count: Counter[int]) -> None:
    mod_total = sum(mod_count.values())
    if mod_total <= 0:
        return
    unmod = round(mod_count.get(0, 0) / mod_total, 4)
    multi = round(sum(v for k, v in mod_count.items() if k >= 2) / mod_total, 4)
    metrics.append(QualityMetric(
        "proteoform_unmod_ratio", unmod, "ratio", PROTEOFORM_CHARACTERIZATION, role=ROLE_QUALITY,
    ))
    metrics.append(QualityMetric(
        "proteoform_multi_mod_ratio", multi, "ratio", PROTEOFORM_CHARACTERIZATION,
        role=ROLE_QUALITY, context={"defined_as": "fraction_with_>=2_unexpected_modifications"},
    ))


def _assemble_proteoform_metrics(
    *,
    stats: _CharacterizationStats,
    pf_total: int,
    pf_pass_count: int,
    protein_counter: Counter[str],
    evalues_pass: list[float],
    meta: tuple[str, float, int | None, int, list[str]],
) -> list[QualityMetric]:
    """Assemble Identification and Proteoform-Characterization metrics."""
    cutoff_type, cutoff_value, mzml_ms2_count, top_limit, header_cols = meta
    unique_proteins = len(protein_counter)
    cutoff_ctx = {"proteoform_cutoff_type": cutoff_type, "proteoform_cutoff_value": cutoff_value}
    constraint = _cutoff_constraint(cutoff_type, cutoff_value, "proteoform")
    metrics: list[QualityMetric] = [
        QualityMetric("proteoform_total", pf_total, "count", IDENTIFICATION, role=ROLE_CONTEXT),
        QualityMetric("proteoform_pass_count", pf_pass_count, "count", IDENTIFICATION,
                      role=ROLE_OBJECTIVE, context=cutoff_ctx, constraint=constraint),
        QualityMetric("unique_proteins_pass", unique_proteins, "count", IDENTIFICATION,
                      role=ROLE_OBJECTIVE, context=cutoff_ctx, constraint=constraint),
    ]
    if unique_proteins:
        metrics.append(QualityMetric(
            "avg_proteoforms_per_protein", round(pf_pass_count / unique_proteins, 2),
            "ratio", IDENTIFICATION, role=ROLE_DERIVED,
        ))
    if mzml_ms2_count:
        metrics.append(QualityMetric(
            "proteoform_yield_ratio", round(pf_pass_count / mzml_ms2_count, 6),
            "ratio", IDENTIFICATION, role=ROLE_DERIVED,
            context={**cutoff_ctx, "denominator_ms2_count": mzml_ms2_count}, constraint=constraint,
        ))
    if (evalue_summary := format_percentile_summary(percentiles(evalues_pass))) is not None:
        metrics.append(QualityMetric(
            "proteoform_evalue_summary", evalue_summary, None, IDENTIFICATION,
            role=ROLE_QUALITY, context=cutoff_ctx,
        ))
    _append_mod_ratio_metrics(metrics, stats.mod_count)
    _append_characterization_metrics(metrics, stats, header_cols)
    if protein_counter:
        top_proteins = [
            {"accession": acc, "proteoform_count": cnt}
            for acc, cnt in protein_counter.most_common(top_limit)
        ]
        metrics.append(QualityMetric(
            "top_proteins_by_proteoform_count", top_proteins, None, IDENTIFICATION,
            role=ROLE_CONTEXT, context={"limit": top_limit},
        ))
    return metrics


def _analyze(
    path: str,
    mzml_ms2_count: int | None,
    profile_override: str | None,
    top_proteins_limit: int,
) -> AnalysisResult:
    pf_total = 0
    pf_pass_count = 0
    evalues_pass: list[float] = []
    protein_counter: Counter[str] = Counter()
    stats = _CharacterizationStats()

    with open(path, encoding="utf-8", errors="replace") as fh:
        miscore_threshold = _read_miscore_threshold(fh)
        toppic_params, header_cols = _parse_toppic_header(fh)
        ptm_mode = profile_override or detect_ptm_mode_from_params(toppic_params)
        cutoff_type = _normalize_cutoff_type(
            toppic_params.get("proteoform_cutoff_type")
            or toppic_params.get("spectrum_cutoff_type")
            or toppic_params.get("cutoff_type"),
        )
        cutoff_value = _safe_float(
            toppic_params.get("proteoform_cutoff_value") or toppic_params.get("spectrum_cutoff_value"),
            0.01,
        )
        for row in csv.DictReader(fh, fieldnames=header_cols, delimiter="\t"):
            acc = row.get("Protein accession", "")
            if acc.startswith("DECOY_"):
                continue
            pf_total += 1
            if not _passes_toppic_cutoff(row, cutoff_type, cutoff_value, "Proteoform-level Q-value"):
                continue
            pf_pass_count += 1
            protein_counter[acc] += 1
            evalues_pass.append(_safe_float(row.get("E-value"), 1.0))
            stats.record(row, miscore_threshold)

    metrics = _assemble_proteoform_metrics(
        stats=stats, pf_total=pf_total, pf_pass_count=pf_pass_count,
        protein_counter=protein_counter, evalues_pass=evalues_pass,
        meta=(cutoff_type, cutoff_value, mzml_ms2_count, top_proteins_limit, header_cols),
    )
    return AnalysisResult(
        tool="",
        file_type="toppic_proteoform",
        profile={"ptm_mode": ptm_mode},
        metrics=metrics,
        raw_params={"toppic_params": toppic_params},
    )
