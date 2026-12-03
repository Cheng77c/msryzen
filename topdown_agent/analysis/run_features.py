"""Run-level coarse data feature extraction for analysis outputs."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_SPECTRA_METRIC_CANDIDATES: tuple[str, ...] = (
    "ms2_count",
    "ms2_spectrum_blocks",
    "total_blocks",
    "ms1_count",
)


def bucket_spectra_count(n: int | float | None) -> str | None:
    """Map an MS2/MS1 spectrum count to a coarse magnitude bucket."""
    if n is None or isinstance(n, bool):
        return None
    try:
        count = int(n)
    except (TypeError, ValueError):
        return None
    if count < 1000:
        return "lt1k"
    if count < 10000:
        return "1k_10k"
    if count < 100000:
        return "10k_100k"
    return "ge100k"


def _extract_spectra_count(metrics_map: Mapping[str, Any]) -> int | None:
    for candidate in _SPECTRA_METRIC_CANDIDATES:
        raw = metrics_map.get(candidate)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            return int(raw)
        except (TypeError, ValueError):
            continue
    return None


def extract_run_features(analysis: Mapping[str, Any] | None) -> dict[str, str | None]:
    """Extract ``instrument_class``, ``spectra_bucket``, and ``ptm_mode`` from an analysis dict."""
    if not isinstance(analysis, Mapping):
        return {"instrument_class": None, "spectra_bucket": None, "ptm_mode": None}
    profile = analysis.get("profile")
    profile_map = profile if isinstance(profile, Mapping) else {}
    raw_metrics = analysis.get("metrics") or []
    metrics_map: dict[str, Any] = {}
    for item in raw_metrics:
        if isinstance(item, Mapping) and item.get("id"):
            metrics_map[str(item["id"])] = item.get("value")
    spectra_count = _extract_spectra_count(metrics_map)
    return {
        "instrument_class": profile_map.get("instrument_class") or None,
        "spectra_bucket": bucket_spectra_count(spectra_count),
        "ptm_mode": profile_map.get("ptm_mode") or None,
    }


__all__ = ["bucket_spectra_count", "extract_run_features"]
