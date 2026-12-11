"""Binary ``.pbf`` spectra container thin analyzer.

Converts vendor raw / mzML data into the PNNL binary ``.pbf`` container
consumed by downstream feature and identification steps. The format is closed and
opaque to us, so this analyzer only reports file size + the sibling mzML's
instrument profile (when one exists alongside the ``.pbf``). It exists so the
conversion step in a pipeline produces a non-null analysis envelope, keeping the
runner / tree_builder code paths uniform.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from topdown_agent.analysis.axes import MS1_SIGNALS
from topdown_agent.analysis._profile import resolve_sibling_mzml_instrument
from topdown_agent.analysis.schema import (
    ROLE_CONTEXT,
    AnalysisResult,
    QualityMetric,
)


def analyze_pbfgen_output(
    path: str,
    profile_override: Optional[str] = None,
) -> AnalysisResult:
    """Return a thin AnalysisResult for a ``.pbf`` file.

    The only inspectable signal is the file size; everything else lives in
    the sibling mzML (if available) and downstream tools' outputs.
    """
    profile_value = profile_override or resolve_sibling_mzml_instrument(path)
    p = Path(path)
    metrics: list[QualityMetric] = []
    error: Optional[str] = None
    try:
        size_bytes = p.stat().st_size
        metrics.append(QualityMetric(
            "pbf_size_bytes", size_bytes, "byte", MS1_SIGNALS,
            role=ROLE_CONTEXT,
            context={"note": "binary container; deeper QC requires sibling mzML or downstream outputs"},
        ))
    except OSError as exc:
        error = str(exc)

    return AnalysisResult(
        tool="",
        file_type="pbf",
        profile={"instrument_class": profile_value},
        metrics=metrics,
        raw_params={},
        error=error,
    )
