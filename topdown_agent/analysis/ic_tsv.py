"""Informed-Proteomics IC result analyzer (pipeline C, compact metrics).

Reads ``_IcTda.tsv`` (FDR-filtered) when present; falls back to ``_IcTarget.tsv``
when FDR merge was skipped. Coverage spans three axes:

- identification (PrSM / protein counts, score / probability summaries)
- ion_source (precursor charge summary)
- deconvolution (Ms1Features-per-PrSM median)
- proteoform_characterization (modification top-5, sequence coverage median)
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any, Optional

from topdown_agent.analysis.axes import (
    DECONVOLUTION,
    IDENTIFICATION,
    ION_SOURCE,
    PROTEOFORM_CHARACTERIZATION,
)
from topdown_agent.analysis._utils import (
    format_percentile_summary,
    percentiles,
    summarize_charges,
    top_n_dict,
)
from topdown_agent.analysis.schema import (
    ROLE_CONTEXT,
    ROLE_OBJECTIVE,
    ROLE_QUALITY,
    AnalysisResult,
    QualityMetric,
)

FDR_STATUS_TARGET_DECOY_MERGED = "target_decoy_merged"
FDR_STATUS_TARGET_ONLY = "target_only"
FDR_STATUS_NO_RESULTS = "no_results"

_MOD_SPLIT_RE = re.compile(r";\s*")


def _ic_file_type() -> str:
    from topdown_agent.service.specs import TOOL_SPECS

    return next(
        (
            tid
            for tid, spec in sorted(TOOL_SPECS.items())
            if "ic_tsv" in {o.type for o in getattr(spec, "outputs", ())}
        ),
        "ic_tsv",
    )


def analyze_mspathfindert_results(
    output_dir: str,
    input_stem: str,
    *,
    qvalue_cutoff: float = 0.01,
    top_proteins_limit: int = 5,
    top_modifications_limit: int = 5,
) -> AnalysisResult:
    """Parse IC identification outputs in ``output_dir`` and emit compact metrics."""
    out = Path(output_dir)
    tda = out / f"{input_stem}_IcTda.tsv"
    target = out / f"{input_stem}_IcTarget.tsv"
    decoy = out / f"{input_stem}_IcDecoy.tsv"
    mzid = out / f"{input_stem}.mzid"

    if not tda.exists() and not target.exists():
        return AnalysisResult(
            tool="",
            file_type=_ic_file_type(),
            profile={},
            error=(
                f"No IC identification result file found in {output_dir} "
                f"(expected {input_stem}_IcTda.tsv or _IcTarget.tsv)"
            ),
        )

    try:
        if tda.exists():
            return _analyze(
                tda,
                file_type="ictda",
                qvalue_cutoff=qvalue_cutoff,
                decoy_path=decoy if decoy.exists() else None,
                mzid_path=mzid if mzid.exists() else None,
                top_proteins_limit=top_proteins_limit,
                top_modifications_limit=top_modifications_limit,
            )
        return _analyze(
            target,
            file_type="ictarget_only",
            qvalue_cutoff=None,
            decoy_path=decoy if decoy.exists() else None,
            mzid_path=mzid if mzid.exists() else None,
            top_proteins_limit=top_proteins_limit,
            top_modifications_limit=top_modifications_limit,
        )
    except Exception as exc:  # pragma: no cover — defensive surface
        return AnalysisResult(
            tool="",
            file_type=_ic_file_type(),
            profile={},
            error=str(exc),
        )


def _safe_int(value: Any) -> Optional[int]:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_mod_names(mod_field: str) -> list[str]:
    if not mod_field or mod_field.strip() in {"", "-"}:
        return []
    out: list[str] = []
    for chunk in _MOD_SPLIT_RE.split(mod_field.strip()):
        chunk = chunk.strip()
        if not chunk:
            continue
        out.append(chunk.split()[0])
    return out


def _round_or_none(values: list[float], digits: int = 4) -> Optional[float]:
    if not values:
        return None
    return round(median(values), digits)


def _pass_constraint(qvalue_cutoff: float | None) -> dict[str, Any] | None:
    """Build structured FDR constraint when a Q-value cutoff applies."""
    if qvalue_cutoff is None:
        return None
    return {"fdr": qvalue_cutoff, "level": "prsm"}


def _analyze(
    path: Path,
    *,
    file_type: str,
    qvalue_cutoff: Optional[float],
    decoy_path: Optional[Path],
    mzid_path: Optional[Path],
    top_proteins_limit: int,
    top_modifications_limit: int,
) -> AnalysisResult:
    prsm_total = 0
    prsm_pass_count = 0
    proteins_total: set[str] = set()
    proteins_pass: set[str] = set()
    speceval: list[float] = []
    qvalues: list[float] = []
    charges: list[int] = []
    probabilities: list[float] = []
    matched_fragments: list[int] = []
    ms1_features_per_prsm: list[int] = []
    sequence_coverage_ratios: list[float] = []
    mod_counter: Counter = Counter()
    protein_pass_counter: Counter = Counter()

    with path.open(encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            prsm_total += 1
            protein = (row.get("ProteinName") or "").strip()
            if protein:
                proteins_total.add(protein)

            sev = _safe_float(row.get("SpecEValue"))
            if sev is not None and sev > 0:
                speceval.append(sev)

            qv = _safe_float(row.get("QValue"))
            if qv is not None:
                qvalues.append(qv)

            ch = _safe_int(row.get("Charge"))
            if ch is not None and ch > 0:
                charges.append(ch)

            passes = (
                qv is None if qvalue_cutoff is None
                else qv is not None and qv <= qvalue_cutoff
            )
            if not passes:
                continue

            prsm_pass_count += 1
            if protein:
                proteins_pass.add(protein)
                protein_pass_counter[protein] += 1

            prob = _safe_float(row.get("Probability"))
            if prob is not None:
                probabilities.append(prob)

            n_frag = _safe_int(row.get("#MatchedFragments"))
            if n_frag is not None:
                matched_fragments.append(n_frag)

            n_ms1 = _safe_int(row.get("Ms1Features"))
            if n_ms1 is not None:
                ms1_features_per_prsm.append(n_ms1)

            start = _safe_int(row.get("Start"))
            end = _safe_int(row.get("End"))
            length = _safe_int(row.get("ProteinLength"))
            if start is not None and end is not None and length and length > 0:
                covered = max(end - start + 1, 0)
                sequence_coverage_ratios.append(round(covered / length, 4))

            for name in _parse_mod_names(row.get("Modifications", "")):
                mod_counter[name] += 1

    if prsm_total == 0:
        fdr_status = FDR_STATUS_NO_RESULTS
    elif file_type == "ictda":
        fdr_status = FDR_STATUS_TARGET_DECOY_MERGED
    else:
        fdr_status = FDR_STATUS_TARGET_ONLY

    cutoff_context = {"qvalue_cutoff": qvalue_cutoff} if qvalue_cutoff is not None else {}
    pass_constraint = _pass_constraint(qvalue_cutoff)
    metrics: list[QualityMetric] = [
        QualityMetric("prsm_total", prsm_total, "count", IDENTIFICATION, role=ROLE_CONTEXT),
        QualityMetric(
            "prsm_pass_count", prsm_pass_count, "count", IDENTIFICATION,
            role=ROLE_OBJECTIVE, context=cutoff_context, constraint=pass_constraint,
        ),
        QualityMetric("unique_proteins_total", len(proteins_total), "count", IDENTIFICATION, role=ROLE_CONTEXT),
        QualityMetric(
            "unique_proteins_pass", len(proteins_pass), "count", IDENTIFICATION,
            role=ROLE_OBJECTIVE, context=cutoff_context, constraint=pass_constraint,
        ),
    ]

    speceval_summary = format_percentile_summary(percentiles(speceval))
    if speceval_summary is not None:
        metrics.append(QualityMetric(
            "speceval_summary", speceval_summary, None, IDENTIFICATION,
            role=ROLE_QUALITY,
        ))

    qv_median = _round_or_none(qvalues, 6)
    if qv_median is not None:
        metrics.append(QualityMetric(
            "qvalue_median", qv_median, None, IDENTIFICATION,
            role=ROLE_QUALITY,
        ))

    prob_median = _round_or_none(probabilities, 4)
    if prob_median is not None:
        metrics.append(QualityMetric(
            "probability_median", prob_median, None, IDENTIFICATION,
            role=ROLE_QUALITY,
        ))

    frag_median = _round_or_none([float(n) for n in matched_fragments], 1)
    if frag_median is not None:
        metrics.append(QualityMetric(
            "matched_fragments_median", frag_median, "count", IDENTIFICATION,
            role=ROLE_QUALITY,
        ))

    charge_summary = summarize_charges(Counter(charges))
    if charge_summary is not None:
        metrics.append(QualityMetric(
            "precursor_charge_summary", charge_summary, None, ION_SOURCE,
            role=ROLE_CONTEXT,
        ))

    ms1_link_median = _round_or_none(
        [float(n) for n in ms1_features_per_prsm], 2,
    )
    if ms1_link_median is not None:
        metrics.append(QualityMetric(
            "ms1_features_per_prsm_median", ms1_link_median, "count", DECONVOLUTION,
            role=ROLE_QUALITY,
        ))

    seq_cov_median = _round_or_none(sequence_coverage_ratios, 4)
    if seq_cov_median is not None:
        metrics.append(QualityMetric(
            "sequence_coverage_median",
            seq_cov_median, "ratio", PROTEOFORM_CHARACTERIZATION,
            role=ROLE_QUALITY,
            context={"defined_as": "(End - Start + 1) / ProteinLength per PrSM"},
        ))

    top_mods = top_n_dict(mod_counter, top_modifications_limit)
    if top_mods is not None:
        metrics.append(QualityMetric(
            "top_modifications", top_mods, "count", PROTEOFORM_CHARACTERIZATION,
            role=ROLE_CONTEXT,
            context={
                "limit": top_modifications_limit,
                "n_unique_mod_names": len(mod_counter),
            },
        ))

    if protein_pass_counter:
        top_proteins = [
            {"accession": acc, "prsm_count": cnt}
            for acc, cnt in protein_pass_counter.most_common(top_proteins_limit)
        ]
        metrics.append(QualityMetric(
            "top_proteins_by_prsm",
            top_proteins, None, IDENTIFICATION,
            role=ROLE_CONTEXT,
            context={"limit": top_proteins_limit},
        ))

    profile = {
        "fdr_status": fdr_status,
        "mzid_present": mzid_path is not None,
        "decoy_present": decoy_path is not None,
    }

    return AnalysisResult(
        tool="",
        file_type=file_type,
        profile=profile,
        metrics=metrics,
        raw_params={},
    )
