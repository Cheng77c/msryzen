"""Data structures emitted by analyzers.

Replaces the legacy nested dict ``{file_type, metrics, warnings, summary}``
shape. The new shape is a flat list of ``QualityMetric`` objects, each tagged
with an axis. Frontend renders by grouping metrics on ``axis``; the LLM
consumes the same list as decision context.

Design choices:
- ``QualityMetric.value`` accepts plain Python types only (int / float / str /
  list / dict / None). Analyzers MUST convert NumPy / Counter / set / tuple
  before constructing the object — ``dataclasses.asdict`` does not coerce.
- ``axis`` is a free-form string by convention only; in practice always one of
  the constants in :mod:`topdown_agent.analysis.axes`.
- ``AnalysisResult.tool`` is filled by the runner (which knows the dispatch
  context), NOT by the analyzer. Multiple deconvolution tools share one
  analyzer, so the analyzer cannot tell which tool ran it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Role taxonomy for metrics — answers "what is this metric used for?".
# See `docs/analysis-fields-reference.md` for the criteria.
ROLE_OBJECTIVE = "objective"       # 目标型: 优化主目标（在 FDR 合格前提下越大越好）
ROLE_DIAGNOSTIC = "diagnostic"     # 诊断型: 偏出正常范围 → 提示异常
ROLE_QUALITY = "quality"           # 质量型: 伴随目标的次要质量信号
ROLE_CONTEXT = "context"           # 背景型: 描述数据本身、不可调
ROLE_DERIVED = "derived"           # 派生型: 从基础 metric 派生出的比例 / 效率

ALL_ROLES: tuple[str, ...] = (
    ROLE_OBJECTIVE,
    ROLE_DIAGNOSTIC,
    ROLE_QUALITY,
    ROLE_CONTEXT,
    ROLE_DERIVED,
)


@dataclass(frozen=True)
class QualityMetric:
    """A single QC observation tagged with its axis and role.

    Attributes:
        id: Stable internal identifier, e.g. ``"ms1_count"``,
            ``"prsm_pass_count"``. Should not collide across analyzers within
            one tool's output, so the same id can appear in two tools (e.g.
            multiple top-down search engines emit ``prsm_pass_count``).
        value: The metric value. Plain types only — analyzers convert
            specialty types (Counter, set, NumPy) before construction.
        unit: Free-form unit hint for the UI (e.g. ``"count"``, ``"ratio"``,
            ``"ppm"``, ``"Da"``, ``"minute"``). ``None`` when the value is
            structured (dict / list).
        axis: One of the axis constants in :mod:`.axes`.
        role: One of ``ALL_ROLES``. Answers "what use does this metric serve":
            optimization target, anomaly diagnostic, secondary quality signal,
            context-only descriptor, or derived ratio. ``None`` while
            analyzers are being migrated.
        context: Optional bag for source-of-truth info (e.g.
            ``{"cutoff_type": "EVALUE", "cutoff_value": 0.01}`` on a
            ``prsm_pass_count`` to disambiguate which cutoff was applied).
    """
    id: str
    value: Any
    unit: str | None
    axis: str
    role: str | None = None
    context: dict | None = None
    constraint: dict | None = None


@dataclass
class AnalysisResult:
    """Per-analyzer-call output. Multiple may be merged in
    ``service.runner._run_analysis`` when one tool produces several files.

    The serialized form (via ``dataclasses.asdict``) is what flows into
    ``metadata["analysis"]`` on the lineage YAML.
    """
    tool: str
    file_type: str
    profile: dict
    metrics: list[QualityMetric] = field(default_factory=list)
    raw_params: dict = field(default_factory=dict)
    error: str | None = None
