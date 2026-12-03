"""mzML quality analyzer.

Emits compact axis-tagged metrics covering five axes:

- chromatography: gradient duration
- ion source: activation methods, MS2 precursor charge summary (compact)
- dynamic sampling: MS1/MS2 counts and ratio
- (MS1/MS2 density removed in v2: low signal-to-display ratio.)

Threshold-driven warnings have been removed; consumers (frontend / LLM)
interpret raw metrics directly.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from typing import Optional

from topdown_agent.analysis.axes import (
    CHROMATOGRAPHY,
    DYNAMIC_SAMPLING,
    ION_SOURCE,
)
from topdown_agent.analysis._profile import detect_instrument_class_from_mzml
from topdown_agent.analysis._utils import summarize_charges
from topdown_agent.analysis.schema import (
    ROLE_CONTEXT,
    AnalysisResult,
    QualityMetric,
)

NS = "http://psi.hupo.org/ms/mzml"


def TAG(name: str) -> str:
    return f"{{{NS}}}{name}"


ACTIVATION_MAP = {
    "MS:1000133": "CID",
    "MS:1000422": "HCD",
    "MS:1000598": "ETD",
    "MS:1000250": "ECD",
    "MS:1000433": "EThcD",
}

_CHARGE_STATE_ACC = "MS:1000041"
_MS_LEVEL_ACC = "MS:1000511"
_SCAN_START_TIME_ACC = "MS:1000016"


def analyze_mzml_quality(
    path: str,
    profile_override: Optional[str] = None,
) -> AnalysisResult:
    """Return :class:`AnalysisResult` for an mzML file."""
    profile_value = profile_override or detect_instrument_class_from_mzml(path)
    try:
        return _analyze(path, profile_value)
    except Exception as exc:  # pragma: no cover — defensive surface
        return AnalysisResult(
            tool="",
            file_type="mzml",
            profile={"instrument_class": profile_value},
            error=str(exc),
        )


def _analyze(path: str, profile_value: str) -> AnalysisResult:
    ms1_count = 0
    ms2_count = 0
    activation_counter: Counter = Counter()
    ms2_charge_counter: Counter = Counter()
    scan_times: list[float] = []
    total_spectra_from_attr = 0

    for _event, elem in ET.iterparse(path, events=("end",)):
        local = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag

        if local == "spectrumList":
            try:
                total_spectra_from_attr = int(elem.get("count", "0"))
            except ValueError:
                pass

        elif local == "spectrum":
            ms_level = None
            scan_start_time = None
            spectrum_activation: set[str] = set()
            precursor_charges: list[int] = []

            for cv in elem.iter(TAG("cvParam")):
                acc = cv.get("accession", "")
                if acc == _MS_LEVEL_ACC:
                    try:
                        ms_level = int(cv.get("value", "0"))
                    except ValueError:
                        pass
                elif acc == _SCAN_START_TIME_ACC:
                    try:
                        scan_start_time = float(cv.get("value", "0"))
                    except ValueError:
                        pass
                elif acc in ACTIVATION_MAP:
                    spectrum_activation.add(ACTIVATION_MAP[acc])
                elif acc == _CHARGE_STATE_ACC:
                    try:
                        precursor_charges.append(int(cv.get("value", "0")))
                    except ValueError:
                        pass

            if ms_level == 1:
                ms1_count += 1
                if scan_start_time is not None:
                    scan_times.append(scan_start_time)
            elif ms_level == 2:
                ms2_count += 1
                if scan_start_time is not None:
                    scan_times.append(scan_start_time)
                for method in spectrum_activation:
                    activation_counter[method] += 1
                for charge in precursor_charges:
                    if charge > 0:
                        ms2_charge_counter[charge] += 1

            elem.clear()

    total_spectra = ms1_count + ms2_count
    if total_spectra == 0 and total_spectra_from_attr > 0:
        total_spectra = total_spectra_from_attr

    gradient_minutes: Optional[float] = None
    if len(scan_times) >= 2:
        gradient_minutes = round(max(scan_times) - min(scan_times), 4)

    metrics: list[QualityMetric] = []

    metrics.append(QualityMetric(
        "ms1_count", ms1_count, "count", DYNAMIC_SAMPLING,
        role=ROLE_CONTEXT,
    ))
    metrics.append(QualityMetric(
        "ms2_count", ms2_count, "count", DYNAMIC_SAMPLING,
        role=ROLE_CONTEXT,
    ))
    if total_spectra > 0:
        metrics.append(QualityMetric(
            "ms1_ms2_ratio",
            round(ms1_count / total_spectra, 4),
            "ratio", DYNAMIC_SAMPLING,
            role=ROLE_CONTEXT,
        ))

    if gradient_minutes is not None:
        metrics.append(QualityMetric(
            "gradient_minutes", gradient_minutes, "minute", CHROMATOGRAPHY,
            role=ROLE_CONTEXT,
        ))

    total_ms2_with_activation = sum(activation_counter.values())
    if total_ms2_with_activation > 0:
        activation_methods = {
            method: round(cnt / total_ms2_with_activation, 4)
            for method, cnt in activation_counter.items()
        }
        metrics.append(QualityMetric(
            "activation_methods", activation_methods, "ratio", ION_SOURCE,
            role=ROLE_CONTEXT,
        ))

    charge_summary = summarize_charges(ms2_charge_counter)
    if charge_summary is not None:
        metrics.append(QualityMetric(
            "ms2_charge_summary", charge_summary, None, ION_SOURCE,
            role=ROLE_CONTEXT,
        ))

    return AnalysisResult(
        tool="",
        file_type="mzml",
        profile={"instrument_class": profile_value},
        metrics=metrics,
        raw_params={},
    )
