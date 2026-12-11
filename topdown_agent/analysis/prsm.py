"""Top-down prsm.tsv quality analyzer (compact metrics)."""
from __future__ import annotations

import csv
from collections import Counter
from statistics import mean, stdev
from typing import Optional

from topdown_agent.analysis.axes import IDENTIFICATION, MS1_SIGNALS, PROTEOFORM_CHARACTERIZATION
from topdown_agent.analysis._profile import detect_ptm_mode_from_params
from topdown_agent.analysis._utils import format_percentile_summary, percentiles
from topdown_agent.analysis.schema import (
    ROLE_CONTEXT,
    ROLE_DERIVED,
    ROLE_DIAGNOSTIC,
    ROLE_OBJECTIVE,
    ROLE_QUALITY,
    AnalysisResult,
    QualityMetric,
)

PARAM_MAP = {
    "Search type": "search_type",
    "Error tolerance for matching masses": "error_tol_ppm",
    "Maximum number of unexpected modifications": "num_shift",
    "Spectrum-level cutoff type": "spectrum_cutoff_type",
    "Spectrum-level cutoff value": "spectrum_cutoff_value",
    "Proteoform-level cutoff type": "proteoform_cutoff_type",
    "Proteoform-level cutoff value": "proteoform_cutoff_value",
    "Common modification file name": "mod_file_name",
}


def _safe_float(val: Optional[str], default: float = 1.0) -> float:
    try:
        return float(val or "")
    except (ValueError, TypeError):
        return default


def _parse_toppic_header(fh) -> tuple[dict, list[str]]:
    """Read parameter block; advance ``fh`` past the column header."""
    params: dict = {}
    for raw_line in fh:
        line = raw_line.rstrip("\n")
        if line.startswith("Data file name\t"):
            return params, line.split("\t")
        if ":" in line and not line.startswith("*"):
            key_raw, _, val_raw = line.partition(":")
            key = key_raw.strip()
            val = val_raw.strip()
            mapped = PARAM_MAP.get(key)
            if mapped:
                if mapped == "error_tol_ppm":
                    val = val.replace("ppm", "").strip()
                    try:
                        params[mapped] = float(val)
                    except ValueError:
                        params[mapped] = val
                elif mapped == "num_shift":
                    try:
                        params[mapped] = int(val)
                    except ValueError:
                        params[mapped] = val
                elif mapped in {"spectrum_cutoff_value", "proteoform_cutoff_value"}:
                    try:
                        params[mapped] = float(val)
                    except ValueError:
                        params[mapped] = val
                else:
                    params[mapped] = val
                    if mapped == "spectrum_cutoff_type":
                        params["cutoff_type"] = val
    raise ValueError("Could not find column header line in PrSM TSV.")


def _normalize_cutoff_type(value: Optional[str], default: str = "FDR") -> str:
    normalized = str(value or default).strip().upper()
    return "EVALUE" if normalized == "EVALUE" else "FDR"


def _passes_toppic_cutoff(
    row: dict[str, str],
    cutoff_type: str,
    cutoff_value: float,
    qvalue_column: str,
) -> bool:
    if cutoff_type == "EVALUE":
        return _safe_float(row.get("E-value"), float("inf")) <= cutoff_value
    return _safe_float(row.get(qvalue_column), 1.0) <= cutoff_value


def _cutoff_constraint(cutoff_type: str, cutoff_value: float, level: str) -> dict[str, float | str]:
    """Build structured filter constraint dict matching a declared cutoff."""
    key = "evalue" if cutoff_type == "EVALUE" else "fdr"
    return {key: cutoff_value, "level": level}


def analyze_toppic_results(
    path: str,
    mzml_ms2_count: Optional[int] = None,
    profile_override: Optional[str] = None,
    top_proteins_limit: int = 5,
) -> AnalysisResult:
    """Parse a top-down ``*_toppic_prsm.tsv`` and emit compact metrics."""
    try:
        return _analyze(path, mzml_ms2_count, profile_override, top_proteins_limit)
    except Exception as exc:  # pragma: no cover — defensive surface
        return AnalysisResult(
            tool="",
            file_type="toppic_prsm",
            profile={},
            error=str(exc),
        )


def _analyze(
    path: str,
    mzml_ms2_count: Optional[int],
    profile_override: Optional[str],
    top_proteins_limit: int,
) -> AnalysisResult:
    prsm_total = 0
    prsm_pass_count = 0
    evalues_pass: list[float] = []
    correction_ppm_values: list[float] = []
    mod_count: Counter = Counter()
    protein_counter: Counter = Counter()
    proteoform_pass_ids: set[str] = set()

    with open(path, encoding="utf-8", errors="replace") as fh:
        toppic_params, header_cols = _parse_toppic_header(fh)
        ptm_mode = profile_override or detect_ptm_mode_from_params(toppic_params)

        spectrum_cutoff_type = _normalize_cutoff_type(
            toppic_params.get("spectrum_cutoff_type") or toppic_params.get("cutoff_type")
        )
        spectrum_cutoff_value = _safe_float(
            toppic_params.get("spectrum_cutoff_value"), 0.01,
        )
        proteoform_cutoff_type = _normalize_cutoff_type(
            toppic_params.get("proteoform_cutoff_type"),
            default=spectrum_cutoff_type,
        )
        proteoform_cutoff_value = _safe_float(
            toppic_params.get("proteoform_cutoff_value"),
            spectrum_cutoff_value,
        )

        reader = csv.DictReader(fh, fieldnames=header_cols, delimiter="\t")
        for row in reader:
            acc = row.get("Protein accession", "")
            if acc.startswith("DECOY_"):
                continue
            prsm_total += 1
            if not _passes_toppic_cutoff(
                row, spectrum_cutoff_type, spectrum_cutoff_value, "Spectrum-level Q-value",
            ):
                continue
            prsm_pass_count += 1
            protein_counter[acc] += 1
            if _passes_toppic_cutoff(
                row, proteoform_cutoff_type, proteoform_cutoff_value, "Proteoform-level Q-value",
            ):
                pf_id = row.get("Proteoform ID", "") or row.get("Prsm ID", "")
                proteoform_pass_ids.add(pf_id)

            evalues_pass.append(_safe_float(row.get("E-value"), 1.0))

            # In this PrSM TSV format, (Adjusted precursor mass - Proteoform mass) is
            # always 0 by construction — they are the same field — so we do
            # not emit a "mass_error" metric from this TSV. precursor_correction
            # (= Adjusted - Precursor) is genuine signal and still computed.
            try:
                prec = float(row.get("Precursor mass", "") or "0")
                adj = float(row.get("Adjusted precursor mass", "") or "0")
                if prec != 0:
                    correction_ppm_values.append((adj - prec) / prec * 1e6)
            except ValueError:
                pass

            try:
                mod_count[int(row.get("# Unexpected modifications", "") or "0")] += 1
            except ValueError:
                pass

    proteoform_pass_count = len(proteoform_pass_ids)
    protein_pass_count = len(protein_counter)

    top_proteins: list[dict] = [
        {"accession": acc, "prsm_count": cnt}
        for acc, cnt in protein_counter.most_common(top_proteins_limit)
    ]

    correction_mean: Optional[float] = None
    correction_std: Optional[float] = None
    if correction_ppm_values:
        correction_mean = round(mean(correction_ppm_values), 2)
        correction_std = (
            round(stdev(correction_ppm_values), 2)
            if len(correction_ppm_values) >= 2 else 0.0
        )

    evalue_summary = format_percentile_summary(percentiles(evalues_pass))

    mod_total = sum(mod_count.values())
    unmod_ratio: Optional[float] = None
    multi_mod_ratio: Optional[float] = None
    if mod_total > 0:
        unmod_ratio = round(mod_count.get(0, 0) / mod_total, 4)
        multi_mod_ratio = round(
            sum(v for k, v in mod_count.items() if k >= 2) / mod_total, 4,
        )

    prsm_yield_ratio: Optional[float] = None
    if mzml_ms2_count:
        prsm_yield_ratio = round(prsm_pass_count / mzml_ms2_count, 6)

    cutoff_context = {
        "spectrum_cutoff_type": spectrum_cutoff_type,
        "spectrum_cutoff_value": spectrum_cutoff_value,
        "proteoform_cutoff_type": proteoform_cutoff_type,
        "proteoform_cutoff_value": proteoform_cutoff_value,
    }

    # Derived ratios that need only this analyzer's own counts.
    proteoform_per_prsm_ratio: Optional[float] = None
    if prsm_pass_count:
        proteoform_per_prsm_ratio = round(proteoform_pass_count / prsm_pass_count, 6)

    spectrum_constraint = _cutoff_constraint(spectrum_cutoff_type, spectrum_cutoff_value, "spectrum")
    proteoform_constraint = _cutoff_constraint(proteoform_cutoff_type, proteoform_cutoff_value, "proteoform")
    metrics: list[QualityMetric] = [
        QualityMetric("prsm_total", prsm_total, "count", IDENTIFICATION, role=ROLE_CONTEXT),
        QualityMetric(
            "prsm_pass_count", prsm_pass_count, "count", IDENTIFICATION,
            role=ROLE_OBJECTIVE, context=cutoff_context, constraint=spectrum_constraint,
        ),
        QualityMetric(
            "proteoform_pass_count", proteoform_pass_count, "count", IDENTIFICATION,
            role=ROLE_OBJECTIVE, context=cutoff_context, constraint=proteoform_constraint,
        ),
        QualityMetric(
            "protein_pass_count", protein_pass_count, "count", IDENTIFICATION,
            role=ROLE_OBJECTIVE, context=cutoff_context, constraint=spectrum_constraint,
        ),
    ]
    if prsm_yield_ratio is not None:
        metrics.append(QualityMetric(
            "prsm_yield_ratio", prsm_yield_ratio, "ratio", IDENTIFICATION,
            role=ROLE_DERIVED,
            context={**cutoff_context, "denominator_ms2_count": mzml_ms2_count},
            constraint=spectrum_constraint,
        ))
    if proteoform_per_prsm_ratio is not None:
        metrics.append(QualityMetric(
            "proteoform_per_prsm_ratio", proteoform_per_prsm_ratio, "ratio",
            IDENTIFICATION,
            role=ROLE_DERIVED,
            context={"defined_as": "proteoform_pass_count / prsm_pass_count"},
        ))
    if evalue_summary is not None:
        metrics.append(QualityMetric(
            "prsm_evalue_summary", evalue_summary, None, IDENTIFICATION,
            role=ROLE_QUALITY,
            context=cutoff_context,
        ))
    if correction_mean is not None:
        metrics.append(QualityMetric(
            "precursor_correction_mean_ppm", correction_mean, "ppm", MS1_SIGNALS,
            role=ROLE_QUALITY,
        ))
    if correction_std is not None:
        metrics.append(QualityMetric(
            "precursor_correction_std_ppm", correction_std, "ppm", MS1_SIGNALS,
            role=ROLE_DIAGNOSTIC,
        ))

    if unmod_ratio is not None:
        metrics.append(QualityMetric(
            "prsm_unmod_ratio", unmod_ratio, "ratio", PROTEOFORM_CHARACTERIZATION,
            role=ROLE_QUALITY,
        ))
    if multi_mod_ratio is not None:
        metrics.append(QualityMetric(
            "prsm_multi_mod_ratio", multi_mod_ratio, "ratio", PROTEOFORM_CHARACTERIZATION,
            role=ROLE_QUALITY,
            context={"defined_as": "fraction_with_>=2_unexpected_modifications"},
        ))
    if top_proteins:
        metrics.append(QualityMetric(
            "top_proteins_by_prsm", top_proteins, None, IDENTIFICATION,
            role=ROLE_CONTEXT,
            context={"limit": top_proteins_limit},
        ))

    return AnalysisResult(
        tool="",
        file_type="toppic_prsm",
        profile={"ptm_mode": ptm_mode},
        metrics=metrics,
        raw_params={"toppic_params": toppic_params},
    )
