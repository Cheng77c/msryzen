"""Binary ``.ms1ft`` feature quality analyzer (compact metrics).

Coverage:

- chromatography: feature_rt_span_minutes, feature_elution_length_p50
- ion_source: feature_charge_summary
- ms1_signals: feature_count, feature_abundance_p50, feature_apex_intensity_p50,
  feature_mono_mass_p50
- deconvolution: feature_likelihood_ratio_p50

MS1 feature table output format (17 columns)::

    FeatureID  MinScan  MaxScan  MinCharge  MaxCharge  MonoMass  RepScan
    RepCharge  RepMz  Abundance  ApexScanNum  ApexIntensity
    MinElutionTime  MaxElutionTime  ElutionLength  Envelope  LikelihoodRatio
"""
from __future__ import annotations

import csv
from collections import Counter
from statistics import median
from typing import Any, Optional

from topdown_agent.analysis.axes import (
    CHROMATOGRAPHY,
    DECONVOLUTION,
    ION_SOURCE,
    MS1_SIGNALS,
)
from topdown_agent.analysis._profile import resolve_sibling_mzml_instrument
from topdown_agent.analysis._utils import summarize_charges
from topdown_agent.analysis.schema import (
    ROLE_CONTEXT,
    ROLE_OBJECTIVE,
    ROLE_QUALITY,
    AnalysisResult,
    QualityMetric,
)


def analyze_promex_ms1ft(
    path: str,
    profile_override: Optional[str] = None,
) -> AnalysisResult:
    profile_value = profile_override or resolve_sibling_mzml_instrument(path)
    try:
        return _analyze(path, profile_value)
    except Exception as exc:  # pragma: no cover — defensive surface
        return AnalysisResult(
            tool="",
            file_type="ms1ft",
            profile={"instrument_class": profile_value},
            error=str(exc),
        )


def _safe_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> Optional[int]:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _median_or_none(values: list[float], digits: int = 4) -> Optional[float]:
    if not values:
        return None
    return round(median(values), digits)


def _analyze(path: str, profile_value: str) -> AnalysisResult:
    feature_count = 0
    mono_masses: list[float] = []
    abundances: list[float] = []
    apex_intensities: list[float] = []
    elution_lengths: list[float] = []
    elution_times: list[float] = []
    likelihood_ratios: list[float] = []
    rep_charges: list[int] = []

    with open(path, encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            feature_count += 1

            mass = _safe_float(row.get("MonoMass"))
            if mass is not None and mass > 0:
                mono_masses.append(mass)

            abundance = _safe_float(row.get("Abundance"))
            if abundance is not None and abundance > 0:
                abundances.append(abundance)

            apex = _safe_float(row.get("ApexIntensity"))
            if apex is not None and apex > 0:
                apex_intensities.append(apex)

            elen = _safe_float(row.get("ElutionLength"))
            if elen is not None and elen >= 0:
                elution_lengths.append(elen)

            min_t = _safe_float(row.get("MinElutionTime"))
            max_t = _safe_float(row.get("MaxElutionTime"))
            if min_t is not None:
                elution_times.append(min_t)
            if max_t is not None:
                elution_times.append(max_t)

            lr = _safe_float(row.get("LikelihoodRatio"))
            if lr is not None:
                likelihood_ratios.append(lr)

            rep_charge = _safe_int(row.get("RepCharge"))
            if rep_charge is not None and rep_charge > 0:
                rep_charges.append(rep_charge)

    metrics: list[QualityMetric] = []

    metrics.append(QualityMetric(
        "feature_count", feature_count, "count", MS1_SIGNALS,
        role=ROLE_OBJECTIVE,
    ))

    abundance_p50 = _median_or_none(abundances, 2)
    if abundance_p50 is not None:
        metrics.append(QualityMetric(
            "feature_abundance_p50", abundance_p50, None, MS1_SIGNALS,
            role=ROLE_CONTEXT,
        ))

    apex_p50 = _median_or_none(apex_intensities, 2)
    if apex_p50 is not None:
        metrics.append(QualityMetric(
            "feature_apex_intensity_p50", apex_p50, None, MS1_SIGNALS,
            role=ROLE_CONTEXT,
        ))

    mass_p50 = _median_or_none(mono_masses, 2)
    if mass_p50 is not None:
        metrics.append(QualityMetric(
            "feature_mono_mass_p50", mass_p50, "Da", MS1_SIGNALS,
            role=ROLE_CONTEXT,
        ))

    elen_p50 = _median_or_none(elution_lengths, 4)
    if elen_p50 is not None:
        metrics.append(QualityMetric(
            "feature_elution_length_p50", elen_p50, "minute", CHROMATOGRAPHY,
            role=ROLE_CONTEXT,
        ))

    if len(elution_times) >= 2:
        metrics.append(QualityMetric(
            "feature_rt_span_minutes",
            round(max(elution_times) - min(elution_times), 4),
            "minute", CHROMATOGRAPHY,
            role=ROLE_CONTEXT,
        ))

    charge_summary = summarize_charges(Counter(rep_charges))
    if charge_summary is not None:
        metrics.append(QualityMetric(
            "feature_charge_summary", charge_summary, None, ION_SOURCE,
            role=ROLE_CONTEXT,
        ))

    lr_p50 = _median_or_none(likelihood_ratios, 4)
    if lr_p50 is not None:
        metrics.append(QualityMetric(
            "feature_likelihood_ratio_p50", lr_p50, None, DECONVOLUTION,
            role=ROLE_QUALITY,
        ))

    return AnalysisResult(
        tool="",
        file_type="ms1ft",
        profile={"instrument_class": profile_value},
        metrics=metrics,
        raw_params={},
    )
