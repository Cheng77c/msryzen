"""Composable 4-phase deep_characterization program orchestrating tuning, PTM, truncation, and SAV."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from ..contracts import PhaseSpec, ProgramMetadata, SearchRequest
from ..protocols import ActionHandler, CascadeJudge, Policy, ResultParser, SearchProgram, ToolAdapter
from ..service_executor import CompositeProgram
from ._ptm_parser import PtmEvidenceParser
from ._truncation_parser import TruncationEvidenceParser
from .param_tuning import ParamTuningProgram, ProposerHook
from .ptm_discovery import PtmDiscoveryProgram
from .sav_mutation import SavMutationProgram
from .truncation_profiling import TruncationProfilingProgram

__all__ = ["DeepCharacterizationProgram"]


class _BaselineObservingProgram:
    """Phase 1 parameter-tuning program that mounts PTM and truncation observers on proteoform outputs."""

    def __init__(
        self,
        *,
        proposer: ProposerHook | None = None,
        require_paired_stats: bool = True,
        min_support: int = 2,
    ) -> None:
        self._inner = ParamTuningProgram(proposer=proposer, require_paired_stats=require_paired_stats)
        self._min_support = min_support

    @property
    def metadata(self) -> ProgramMetadata:
        return self._inner.metadata

    def extra_parsers(self) -> dict[str, tuple[ResultParser, ...]]:
        """Populate WorldState with initial PTM shift clusters and truncation evidence during Phase 1."""
        return {
            "proteoform_table": (
                PtmEvidenceParser(min_support=self._min_support),
                TruncationEvidenceParser(),
            )
        }

    def build_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return self._inner.build_policy(adapter, request)

    def build_fallback_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return self._inner.build_fallback_policy(adapter, request)

    def build_judge(self, request: SearchRequest) -> CascadeJudge:
        primary = "proteoform_pass_count" if request.primary_metric == "primary" else request.primary_metric
        secondary = "named_ptm_count" if request.secondary_metric in (None, "secondary") else request.secondary_metric
        return self._inner.build_judge(replace(request, primary_metric=primary, secondary_metric=secondary))

    def elite_dimensions(self, request: SearchRequest) -> dict[str, str]:
        dims = {"depth": "proteoform_pass_count", "named_ptm": "named_ptm_count"}
        extra = request.metadata.get("elite_dimensions")
        if isinstance(extra, Mapping):
            for dim, metric in extra.items():
                dims[str(dim)] = str(metric)
        return dims


class _PtmWithTruncationObserver:
    """Phase 2 PTM discovery wrapper keeping TruncationEvidenceParser paired keys on Phase 2 incumbents."""

    def __init__(self, *, require_paired_stats: bool = True, min_support: int = 2) -> None:
        self._inner = PtmDiscoveryProgram(require_paired_stats=require_paired_stats, min_support=min_support)
        self._min_support = min_support

    @property
    def metadata(self) -> ProgramMetadata:
        return self._inner.metadata

    def action_handlers(self, adapter: ToolAdapter | None = None) -> dict[str, ActionHandler]:
        return self._inner.action_handlers(adapter)

    def extra_parsers(self) -> dict[str, tuple[ResultParser, ...]]:
        """Mount both PtmEvidenceParser and TruncationEvidenceParser so Phase 3 has paired keys."""
        return {
            "proteoform_table": (
                PtmEvidenceParser(min_support=self._min_support),
                TruncationEvidenceParser(),
            )
        }

    def build_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return self._inner.build_policy(adapter, request)

    def build_fallback_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return self._inner.build_fallback_policy(adapter, request)

    def build_judge(self, request: SearchRequest) -> CascadeJudge:
        return self._inner.build_judge(request)

    def elite_dimensions(self, request: SearchRequest) -> dict[str, str]:
        return self._inner.elite_dimensions(request)


def _build_deep_phases(
    *,
    proposer: ProposerHook | None,
    variant_table_path: str | Path | None,
    require_paired_stats: bool,
    min_support: int,
    max_expansion_ratio: float,
) -> tuple[tuple[PhaseSpec, SearchProgram], ...]:
    return (
        (
            PhaseSpec(
                phase_id="baseline_tuning",
                program_name="param_tuning",
                budget_weight=0.35,
                objective="balanced",
                description="Baseline parameter tuning with PTM and truncation evidence observers.",
            ),
            _BaselineObservingProgram(
                proposer=proposer, require_paired_stats=require_paired_stats, min_support=min_support,
            ),
        ),
        (
            PhaseSpec(
                phase_id="ptm_discovery",
                program_name="ptm_discovery",
                budget_weight=0.25,
                objective="annotation",
                description="Evidence-driven PTM catalog matching, novel shift promotion, and localization.",
            ),
            _PtmWithTruncationObserver(require_paired_stats=require_paired_stats, min_support=min_support),
        ),
        (
            PhaseSpec(
                phase_id="truncation_profiling",
                program_name="truncation_profiling",
                budget_weight=0.20,
                objective="balanced",
                description="Proteoform boundary classification, cleavage motifs, and protein lineages.",
            ),
            TruncationProfilingProgram(require_paired_stats=require_paired_stats),
        ),
        (
            PhaseSpec(
                phase_id="sav_mutation",
                program_name="sav_mutation",
                budget_weight=0.20,
                objective="sav_disambiguation",
                description="Targeted variant FASTA construction and PTM vs SAV disambiguation.",
            ),
            SavMutationProgram(variant_table_path=variant_table_path, max_expansion_ratio=max_expansion_ratio),
        ),
    )


class DeepCharacterizationProgram(CompositeProgram):
    """Four-phase deep proteoform characterization sharing one WorldState and weighted budget."""

    def __init__(
        self,
        *,
        proposer: ProposerHook | None = None,
        variant_table_path: str | Path | None = None,
        require_paired_stats: bool = True,
        min_support: int = 2,
        max_expansion_ratio: float = 1.25,
    ) -> None:
        phases = _build_deep_phases(
            proposer=proposer,
            variant_table_path=variant_table_path,
            require_paired_stats=require_paired_stats,
            min_support=min_support,
            max_expansion_ratio=max_expansion_ratio,
        )
        super().__init__(
            name="deep_characterization",
            phases=phases,
            title="Deep Proteoform Characterization",
            description=(
                "Four-phase composable search program chaining baseline parameter tuning, "
                "PTM discovery, truncation profiling, and targeted SAV verification."
            ),
        )
