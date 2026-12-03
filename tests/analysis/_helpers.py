"""Test helpers for the post-refactor analysis layer.

The analyzers now return :class:`AnalysisResult` dataclasses carrying a list
of :class:`QualityMetric` items rather than nested ``{metrics, warnings,
summary}`` dicts. These helpers let existing tests pivot to the new shape
without each one re-doing the lookup boilerplate.
"""
from __future__ import annotations

from typing import Any

from topdown_agent.analysis.schema import AnalysisResult, QualityMetric


def metrics_by_id(result: AnalysisResult) -> dict[str, QualityMetric]:
    """Return ``{metric.id: metric}``. Last-write-wins on duplicates (none expected)."""
    return {m.id: m for m in result.metrics}


def metric_value(result: AnalysisResult, metric_id: str, default: Any = None) -> Any:
    m = metrics_by_id(result).get(metric_id)
    return m.value if m is not None else default


def metric_axes(result: AnalysisResult) -> set[str]:
    return {m.axis for m in result.metrics}


def has_metric(result: AnalysisResult, metric_id: str) -> bool:
    return metric_id in metrics_by_id(result)
