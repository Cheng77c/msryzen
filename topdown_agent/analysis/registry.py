"""Product analyzers by id: what a tool.yaml's ``analysis.analyzers`` names (L2b §3.3).

Every entry takes the product file's path and the keyword arguments its declaration passes, and
returns an :class:`AnalysisResult`. An analyzer is keyed by what it reads, never by the tool
that wrote the file: two tools writing the same format share one.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from topdown_agent.analysis.feature import analyze_topfd_feature_quality
from topdown_agent.analysis.msalign import analyze_msalign_quality
from topdown_agent.analysis.mspathfindert import analyze_mspathfindert_results
from topdown_agent.analysis.mzml import analyze_mzml_quality
from topdown_agent.analysis.pbfgen import analyze_pbfgen_output
from topdown_agent.analysis.promex_ms1ft import analyze_promex_ms1ft
from topdown_agent.analysis.proteoform import analyze_toppic_proteoforms
from topdown_agent.analysis.prsm import analyze_toppic_results
from topdown_agent.analysis.schema import AnalysisResult


def _identification_tables(path: str, **kwargs: Any) -> AnalysisResult:
    """The MSPathFinderT reader takes the directory and the run's stem; any one of the run's
    ``<stem>_Ic*.tsv`` tables names both."""
    seed = Path(path)
    return analyze_mspathfindert_results(str(seed.parent), seed.name.split("_Ic")[0], **kwargs)


ANALYZERS: dict[str, Callable[..., AnalysisResult]] = {
    "mzml_quality": analyze_mzml_quality,
    "feature_quality": analyze_topfd_feature_quality,
    "msalign_quality": analyze_msalign_quality,
    "prsm_table": analyze_toppic_results,
    "proteoform_table": analyze_toppic_proteoforms,
    "ic_identification_tables": _identification_tables,
    "ms1ft_features": analyze_promex_ms1ft,
    "pbf_file": analyze_pbfgen_output,
}
