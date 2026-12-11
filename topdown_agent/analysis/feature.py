"""Top-down ms2.feature quality analyzer (compact metrics)."""
from __future__ import annotations

import csv
from typing import Optional

from topdown_agent.analysis.axes import (
    CHROMATOGRAPHY,
    DECONVOLUTION,
    MS1_SIGNALS,
)
from topdown_agent.analysis._profile import resolve_sibling_mzml_instrument
from topdown_agent.analysis._utils import percentiles
from topdown_agent.analysis.schema import (
    ROLE_CONTEXT,
    ROLE_DIAGNOSTIC,
    ROLE_QUALITY,
    AnalysisResult,
    QualityMetric,
)

_SENTINEL_SCORE = -1000.0


def analyze_topfd_feature_quality(
    path: str,
    reference_ms2_count: Optional[int] = None,
    profile_override: Optional[str] = None,
) -> AnalysisResult:
    profile_value = profile_override or resolve_sibling_mzml_instrument(path)
    try:
        return _analyze(path, reference_ms2_count, profile_value)
    except Exception as exc:  # pragma: no cover — defensive surface
        return AnalysisResult(
            tool="",
            file_type="topfd_feature",
            profile={"instrument_class": profile_value},
            error=str(exc),
        )


def _alt_deconv_source() -> str:
    from topdown_agent.runtime.experimentalist import tool_roles
    from topdown_agent.service.specs import TOOL_SPECS

    return next(
        (
            tid
            for tid, spec in sorted(TOOL_SPECS.items())
            if getattr(spec, "origin", "builtin") == "builtin"
            and "deconvolution" in getattr(spec, "capabilities", ())
            and tid != tool_roles.DECONV_TOOL
        ),
        "alt_deconv",
    )


def _detect_source(header_cols: list[str], score_samples: list[float]) -> str:
    if (
        "Precursor_neutral_monoisotopic_mass" not in header_cols
        and "Precursor_monoisotopic_mz" in header_cols
    ):
        return _alt_deconv_source()
    if score_samples and all(0.0 <= s <= 1.0 for s in score_samples):
        return "topfd_modern"
    return "topfd_legacy"


def _analyze(
    path: str,
    reference_ms2_count: Optional[int],
    profile_value: str,
) -> AnalysisResult:
    total_rows = 0
    intensities: list[float] = []
    feature_times: list[float] = []
    spectrum_ids: set[str] = set()
    linked_spectra: set[str] = set()
    legacy_high_quality_spectra: set[str] = set()
    score_samples: list[float] = []

    with open(path, encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        header_cols = list(reader.fieldnames or [])
        for row in reader:
            total_rows += 1
            spectrum_id = str(row.get("Spectrum_ID") or row.get("Spec_ID") or total_rows)
            spectrum_ids.add(spectrum_id)

            try:
                score = float(row.get("Fraction_feature_score", "") or _SENTINEL_SCORE)
            except ValueError:
                score = _SENTINEL_SCORE
            if score != _SENTINEL_SCORE:
                score_samples.append(score)

            try:
                intensity = float(row.get("Fraction_feature_intensity", "") or "0")
            except ValueError:
                intensity = 0.0

            try:
                rt = float(
                    row.get("Fraction_feature_time_apex", "")
                    or row.get("Fraction_feature_apex_time", "")
                    or "0"
                )
            except ValueError:
                rt = 0.0

            if score != _SENTINEL_SCORE:
                linked_spectra.add(spectrum_id)
                if rt > 0:
                    feature_times.append(rt)
            if score > 0:
                legacy_high_quality_spectra.add(spectrum_id)
            if intensity > 0:
                intensities.append(intensity)

    if total_rows == 0:
        raise ValueError("Feature file contains no data rows.")

    source = _detect_source(header_cols, score_samples)
    score_legacy_meaningful = (source == "topfd_legacy")

    # feature_linked_ratio only makes sense if we have an EXTERNAL MS2 count
    # (e.g. from the sibling mzML). Falling back to the feature file's own
    # spectrum_ids makes the ratio identically 1, which is uninformative —
    # so we only emit the metric when reference_ms2_count is supplied.
    ratio_denominator: Optional[int] = reference_ms2_count
    feature_linked_ratio: Optional[float] = None
    if ratio_denominator:
        feature_linked_ratio = round(len(linked_spectra) / ratio_denominator, 4)
    # legacy_high_quality_ratio still uses the spectrum_ids fallback because
    # its numerator (score > 0) is a strict subset of spectrum_ids, so the
    # ratio is a meaningful within-file quality summary even without an mzML.
    legacy_denominator = ratio_denominator or len(spectrum_ids)

    legacy_high_quality_ratio: Optional[float] = None
    if score_legacy_meaningful and legacy_denominator:
        legacy_high_quality_ratio = round(
            len(legacy_high_quality_spectra) / legacy_denominator, 4,
        )

    intensity_stats = percentiles(intensities)
    intensity_p95 = intensity_stats.get("p95")
    intensity_p5 = intensity_stats.get("p5")
    dynamic_range_p95_p5: Optional[float] = None
    if intensity_p95 is not None and intensity_p5 is not None and intensity_p5 > 0:
        dynamic_range_p95_p5 = round(intensity_p95 / intensity_p5, 2)

    rt_span: Optional[float] = None
    if len(feature_times) >= 2:
        rt_span = round(max(feature_times) - min(feature_times), 2)

    metrics: list[QualityMetric] = []

    metrics.append(QualityMetric(
        "feature_total_rows", total_rows, "count", DECONVOLUTION,
        role=ROLE_CONTEXT,
        context={"source": source},
    ))
    if feature_linked_ratio is not None:
        metrics.append(QualityMetric(
            "feature_linked_ratio",
            feature_linked_ratio, "ratio", DECONVOLUTION,
            role=ROLE_DIAGNOSTIC,
            context={
                "denominator_source": (
                    "reference_ms2_count" if reference_ms2_count else "unique_spectrum_count"
                ),
                "denominator": ratio_denominator,
            },
        ))
    if legacy_high_quality_ratio is not None:
        metrics.append(QualityMetric(
            "topfd_legacy_high_quality_ratio",
            legacy_high_quality_ratio, "ratio", DECONVOLUTION,
            role=ROLE_QUALITY,
            context={"applies_to": "topfd_legacy_only", "source": source},
        ))

    if dynamic_range_p95_p5 is not None:
        metrics.append(QualityMetric(
            "feature_dynamic_range_p95_p5",
            dynamic_range_p95_p5, "ratio", MS1_SIGNALS,
            role=ROLE_QUALITY,
            context={"intensity_p95": intensity_p95, "intensity_p5": intensity_p5},
        ))

    if rt_span is not None:
        metrics.append(QualityMetric(
            "feature_rt_span_minutes", rt_span, "minute", CHROMATOGRAPHY,
            role=ROLE_CONTEXT,
        ))

    return AnalysisResult(
        tool="",
        file_type="topfd_feature",
        profile={"instrument_class": profile_value, "feature_source": source},
        metrics=metrics,
        raw_params={},
    )
