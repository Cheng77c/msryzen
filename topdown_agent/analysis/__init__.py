"""Top-down proteomics QC analyzers.

Every analyzer returns an :class:`AnalysisResult` carrying a list of
axis-tagged :class:`QualityMetric` objects. Threshold-driven warnings are
no longer emitted — consumers (frontend / LLM) interpret the raw metrics
directly.

The 8 active QC axes are defined in :mod:`.axes`; metric authoring
conventions live in :mod:`.schema`.
"""
from topdown_agent.analysis.feature import analyze_topfd_feature_quality
from topdown_agent.analysis.msalign import analyze_msalign_quality
from topdown_agent.analysis.mspathfindert import analyze_mspathfindert_results
from topdown_agent.analysis.mzml import analyze_mzml_quality
from topdown_agent.analysis.pbfgen import analyze_pbfgen_output
from topdown_agent.analysis.promex_ms1ft import analyze_promex_ms1ft
from topdown_agent.analysis.proteoform import analyze_toppic_proteoforms
from topdown_agent.analysis.prsm import analyze_toppic_results
from topdown_agent.analysis.run_features import bucket_spectra_count, extract_run_features
from topdown_agent.analysis.schema import AnalysisResult, QualityMetric

__all__ = [
    "AnalysisResult",
    "QualityMetric",
    "analyze_msalign_quality",
    "analyze_mspathfindert_results",
    "analyze_mzml_quality",
    "analyze_pbfgen_output",
    "analyze_promex_ms1ft",
    "analyze_topfd_feature_quality",
    "analyze_toppic_proteoforms",
    "analyze_toppic_results",
    "bucket_spectra_count",
    "extract_run_features",
]
