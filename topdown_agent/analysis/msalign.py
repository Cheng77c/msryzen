"""TopFD/FlashDeconv msalign quality analyzer.

Compact axis-tagged metrics:

- deconvolution: total_blocks, deconv_coverage,
  precursor_mass_summary (single-line string)
- MS2 signals: peaks_per_spectrum_summary (single-line string)
"""
from __future__ import annotations

from typing import Optional

from topdown_agent.analysis.axes import DECONVOLUTION, MS2_SIGNALS
from topdown_agent.analysis._profile import resolve_sibling_mzml_instrument
from topdown_agent.analysis._utils import format_percentile_summary, percentiles
from topdown_agent.analysis.schema import (
    ROLE_CONTEXT,
    ROLE_DIAGNOSTIC,
    AnalysisResult,
    QualityMetric,
)

_HEADER_MAP = {
    "MS/MS signal/noise ratio": "ms2_sn",
    "Maximum charge": "max_charge",
    "Number of MS1 scans": "ms1_scans",
    "Number of MS/MS scans": "ms2_scans",
}


def analyze_msalign_quality(
    path: str,
    mzml_ms2_count: Optional[int] = None,
    profile_override: Optional[str] = None,
) -> AnalysisResult:
    profile_value = profile_override or resolve_sibling_mzml_instrument(path)
    try:
        return _analyze(path, mzml_ms2_count, profile_value)
    except Exception as exc:  # pragma: no cover — defensive surface
        return AnalysisResult(
            tool="",
            file_type="msalign",
            profile={"instrument_class": profile_value},
            error=str(exc),
        )


def _analyze(
    path: str,
    mzml_ms2_count: Optional[int],
    profile_value: str,
) -> AnalysisResult:
    raw_params: dict = {}
    total_blocks = 0
    empty_blocks = 0
    nonempty_blocks = 0
    precursor_masses: list[float] = []
    peaks_per_spectrum: list[int] = []

    in_block = False
    peak_count = 0
    fields: dict[str, str] = {}
    header_done = False

    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")

            if line.startswith("#") and not header_done:
                raw = line.lstrip("#").strip()
                if ":" in raw:
                    key_raw, _, val_raw = raw.partition(":")
                    key = key_raw.strip()
                    val_str = val_raw.strip()
                    mapped = _HEADER_MAP.get(key)
                    if mapped:
                        try:
                            raw_params[mapped] = (
                                float(val_str) if "." in val_str else int(val_str)
                            )
                        except ValueError:
                            raw_params[mapped] = val_str
                continue

            if line == "BEGIN IONS":
                header_done = True
                in_block = True
                peak_count = 0
                fields = {}
                continue

            if line == "END IONS":
                total_blocks += 1
                if peak_count == 0:
                    empty_blocks += 1
                else:
                    nonempty_blocks += 1
                    peaks_per_spectrum.append(peak_count)
                if "PRECURSOR_MASS" in fields:
                    try:
                        precursor_masses.append(float(fields["PRECURSOR_MASS"]))
                    except ValueError:
                        pass
                in_block = False
                continue

            if in_block:
                if "=" in line:
                    k, _, v = line.partition("=")
                    fields[k.strip()] = v.strip()
                elif line and line[0].isdigit():
                    peak_count += 1

    ms2_total = mzml_ms2_count or raw_params.get("ms2_scans")
    deconv_coverage: Optional[float] = None
    if ms2_total:
        deconv_coverage = round(nonempty_blocks / ms2_total, 4)

    metrics: list[QualityMetric] = []

    metrics.append(QualityMetric(
        "total_blocks", total_blocks, "count", DECONVOLUTION,
        role=ROLE_CONTEXT,
    ))
    if deconv_coverage is not None:
        metrics.append(QualityMetric(
            "deconv_coverage", deconv_coverage, "ratio", DECONVOLUTION,
            role=ROLE_DIAGNOSTIC,
            context={
                "denominator_source": (
                    "mzml_ms2_count" if mzml_ms2_count else "header_ms2_scans"
                ),
                "denominator": ms2_total,
            },
        ))

    mass_summary = format_percentile_summary(percentiles(precursor_masses))
    if mass_summary is not None:
        metrics.append(QualityMetric(
            "precursor_mass_summary", mass_summary, "Da", DECONVOLUTION,
            role=ROLE_CONTEXT,
        ))

    peaks_summary = format_percentile_summary(
        percentiles([float(p) for p in peaks_per_spectrum])
    )
    if peaks_summary is not None:
        metrics.append(QualityMetric(
            "peaks_per_spectrum_summary", peaks_summary, "count", MS2_SIGNALS,
            role=ROLE_CONTEXT,
        ))

    return AnalysisResult(
        tool="",
        file_type="msalign",
        profile={"instrument_class": profile_value},
        metrics=metrics,
        raw_params=raw_params,
    )
