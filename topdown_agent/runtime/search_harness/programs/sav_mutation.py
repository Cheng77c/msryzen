"""Targeted SAV mutation verification policy and SearchProgram plugin."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from topdown_agent.common import jsonio
from topdown_agent.runtime.experimentalist import sav_table, variant_fasta

from ..contracts import (
    Action,
    BuildVariantFastaAction,
    EvidenceRecord,
    PipelineSpec,
    ProgramMetadata,
    SearchAxis,
    SearchRequest,
)
from ..protocols import ActionHandler, CascadeJudge, Policy, ResultParser, ToolAdapter
from ..ptm_catalog import is_artifact_mass_shift
from ..service_executor import TuneParamsActionHandler
from ..tool_adapter import CapabilityError, RegistryToolAdapter
from ..world_state import WorldState
from ._ptm_parser import PtmEvidenceParser
from ._sav_builder import FASTA_EXTS, BuildVariantFastaActionHandler
from ._sav_judge import DEFAULT_MAX_EXPANSION_RATIO, SavDisambiguationJudge, SavJudgeConfig
from ._sav_parser import (
    SavDisambiguationParser,
    canonical_accession_keys,
    read_confined_fasta,
    read_confined_variant_table,
)
from ._tsv_io import parse_finite_float

_COMPATIBLE_SAV_ANALYZERS = frozenset({"proteoform_table", "ic_identification_tables"})

__all__ = [
    "BuildVariantFastaActionHandler",
    "SavDisambiguationJudge",
    "SavDisambiguationParser",
    "SavJudgeConfig",
    "SavMutationPolicy",
    "SavMutationProgram",
]


def _find_base_fasta(request: SearchRequest, state: WorldState) -> str | None:
    meta_fasta = request.metadata.get("base_fasta")
    if isinstance(meta_fasta, str) and meta_fasta.strip():
        return meta_fasta.strip()
    inc = state.get_trial(state.incumbent_id)
    for pool in (request.inputs, inc.inputs if inc is not None else ()):
        for item in pool:
            if item.lower().endswith(FASTA_EXTS):
                return item
    for step in request.pipeline.steps:
        for item in step.static_inputs:
            if item.lower().endswith(FASTA_EXTS):
                return item
        for val in step.base_params.values():
            if isinstance(val, str) and val.lower().endswith(FASTA_EXTS):
                return val
    return None


def _spans_from_intervals(
    raw_intervals: Any,
    index: Mapping[str, int],
    base_records: list[tuple[str, str]],
) -> list[tuple[str, str, int, int]]:
    if not isinstance(raw_intervals, list):
        return []
    spans: list[tuple[str, str, int, int]] = []
    for item in raw_intervals:
        if not isinstance(item, Mapping):
            continue
        acc = str(item.get("accession") or "").strip()
        rec_idx = next((index[k] for k in canonical_accession_keys(acc) if k in index), None)
        if rec_idx is None:
            continue
        seq = base_records[rec_idx][1]
        start = max(1, int(item.get("start") or 1))
        end = min(len(seq), int(item.get("end") or len(seq)))
        if start <= end:
            spans.append((acc, seq, start, end))
    return spans


def _spans_from_proteins(
    raw_prots: Any,
    index: Mapping[str, int],
    base_records: list[tuple[str, str]],
) -> list[tuple[str, str, int, int]]:
    if not isinstance(raw_prots, (list, tuple)):
        return []
    spans: list[tuple[str, str, int, int]] = []
    for raw_acc in raw_prots:
        acc = str(raw_acc).strip()
        rec_idx = next((index[k] for k in canonical_accession_keys(acc) if k in index), None)
        if rec_idx is not None:
            seq = base_records[rec_idx][1]
            spans.append((acc, seq, 1, len(seq)))
    return spans


def _cluster_target_spans(
    payload: Mapping[str, Any],
    base_records: list[tuple[str, str]],
) -> list[tuple[str, str, int, int]]:
    index = variant_fasta._index_fasta(base_records)
    spans = _spans_from_intervals(payload.get("intervals"), index, base_records)
    if spans:
        return spans
    spans = _spans_from_proteins(payload.get("proteins") or payload.get("accessions"), index, base_records)
    if spans:
        return spans
    return [(header.split()[0], seq, 1, len(seq)) for header, seq in base_records[:5] if header.split()]


def _append_span_variants(
    span: tuple[str, str, int, int],
    subs: tuple[sav_table.AASubstitutionMatch, ...],
    seen: set[tuple[str, int, str, str]],
    out: list[dict[str, Any]],
    limit: int,
) -> bool:
    acc, seq, start, end = span
    for sub in subs:
        for pos in range(start, end + 1):
            vkey = (acc, pos, sub.ref, sub.alt)
            if seq[pos - 1] != sub.ref or vkey in seen:
                continue
            seen.add(vkey)
            out.append({"accession": acc, "position": pos, "ref": sub.ref, "alt": sub.alt})
            if len(out) >= limit:
                return True
    return False


def _candidates_from_shift_clusters(
    state: WorldState,
    base_fasta: str,
    *,
    anchor: str | None,
    tolerance_da: float,
    max_candidates: int,
) -> tuple[list[dict[str, Any]], int]:
    clusters = state.evidence.by_kind("ptm_shift_cluster")
    if not clusters:
        return [], 0
    valid_clusters = [
        (
            mass,
            [str(r).upper() for r in (rec.payload.get("candidate_residues") or ()) if isinstance(r, str)],
            rec.payload,
        )
        for rec in clusters
        if (mass := parse_finite_float(rec.payload.get("center_mass_da"))) is not None
        and not is_artifact_mass_shift(mass)
    ]
    if not valid_clusters:
        return [], len(clusters)

    base_records = read_confined_fasta(base_fasta, anchor=anchor)
    variants: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str, str]] = set()
    for mass, res_list, payload in valid_clusters:
        subs = sav_table.match_substitutions(mass, tolerance_da=tolerance_da, residues=res_list or None)
        if not subs:
            continue
        for span in _cluster_target_spans(payload, base_records):
            if _append_span_variants(span, subs, seen, variants, max_candidates):
                return variants, len(clusters)
    return variants, len(clusters)


def _action_signature(action: Action) -> str:
    if isinstance(action, BuildVariantFastaAction):
        return jsonio.dumps(
            {"kind": action.kind, "base_fasta": action.base_fasta, "variants": list(action.variants)},
            sort_keys=True,
            ensure_ascii=True,
        )
    return jsonio.dumps({"kind": action.kind}, sort_keys=True, ensure_ascii=True)


def _merge_unique_variants(primary: list[dict[str, Any]], extra: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged = list(primary)
    seen = {(v["accession"], v["position"], v["ref"], v["alt"]) for v in merged}
    for item in extra:
        vkey = (item["accession"], item["position"], item["ref"], item["alt"])
        if vkey not in seen:
            seen.add(vkey)
            merged.append(item)
    return merged


class SavMutationPolicy:
    """Offline dual-entry policy proposing BuildVariantFastaAction from shift clusters or local VCF."""

    def __init__(
        self,
        *,
        request: SearchRequest,
        variant_table_path: str | Path | None = None,
        tolerance_da: float = sav_table.DEFAULT_TOLERANCE_DA,
        max_candidates: int = 40,
    ) -> None:
        self._request = request
        self._variant_table_path = variant_table_path
        self._tolerance_da = tolerance_da
        self._max_candidates = max_candidates

    def _effective_table_path(self) -> str | None:
        if self._variant_table_path is not None:
            return str(self._variant_table_path)
        raw = self._request.metadata.get("variant_table_path")
        return str(raw) if isinstance(raw, (str, Path)) and str(raw).strip() else None

    async def _gather_candidates(
        self, state: WorldState, base_fasta: str | None, table_path: str | None,
    ) -> tuple[list[dict[str, Any]], int]:
        variants: list[dict[str, Any]] = []
        checked_clusters = 0
        if table_path is not None:
            specs, _invalid = await asyncio.to_thread(
                read_confined_variant_table, table_path, anchor=self._request.workspace_anchor,
            )
            variants.extend(
                {"accession": sp.accession, "position": sp.position, "ref": sp.ref, "alt": sp.alt}
                for sp in specs[: self._max_candidates]
            )
        if base_fasta is not None and len(variants) < self._max_candidates:
            blind_vars, checked_clusters = await asyncio.to_thread(
                _candidates_from_shift_clusters,
                state,
                base_fasta,
                anchor=self._request.workspace_anchor,
                tolerance_da=self._tolerance_da,
                max_candidates=self._max_candidates - len(variants),
            )
            variants = _merge_unique_variants(variants, blind_vars)
        return variants, checked_clusters

    async def propose(
        self,
        state: WorldState,
        axes: tuple[SearchAxis, ...],
        *,
        phase: str,
        cycle: int,
        max_candidates: int,
    ) -> tuple[Action, ...]:
        del axes
        base_fasta = _find_base_fasta(self._request, state)
        table_path = self._effective_table_path()
        variants, checked_clusters = await self._gather_candidates(state, base_fasta, table_path)
        if not base_fasta or not variants:
            state.evidence.add(
                EvidenceRecord(
                    evidence_id=f"{phase}:sav_skip",
                    kind="sav_skip",
                    source_trial_id=state.incumbent_id or state.baseline_id or f"{phase}_policy",
                    payload={
                        "reason": "no_sav_candidates",
                        "phase": phase,
                        "cycle": cycle,
                        "has_variant_table": table_path is not None,
                        "shift_clusters_checked": checked_clusters,
                    },
                    confidence=1.0,
                    artifact_rel=Path(base_fasta).name if base_fasta else "sav_mutation",
                )
            )
            return ()

        act = BuildVariantFastaAction(
            base_fasta=base_fasta,
            variants=tuple(variants),
            output_name=f"sav_variants_c{cycle}.fasta",
            rationale=f"{phase} cycle {cycle}: targeted SAV verification ({len(variants)} candidate(s))",
        )
        tried = {_action_signature(t.action) for t in state.query_trials(split="selection")}
        if _action_signature(act) in tried or max_candidates < 1:
            return ()
        return (act,)


class SavMutationProgram:
    """Decoupled SearchProgram for offline SAV candidate generation and PTM/SAV disambiguation."""

    def __init__(
        self,
        *,
        variant_table_path: str | Path | None = None,
        max_variants_per_protein: int = 10,
        max_total_variants: int = 200,
        max_expansion_ratio: float = DEFAULT_MAX_EXPANSION_RATIO,
        min_delta_log10_evalue: float = 1.0,
        min_fragment_support: int = 4,
    ) -> None:
        self._variant_table_path = variant_table_path
        self._max_per_protein = max_variants_per_protein
        self._max_total = max_total_variants
        self._max_expansion_ratio = max_expansion_ratio
        self._min_delta_e = min_delta_log10_evalue
        self._min_frags = min_fragment_support
        self._metadata = ProgramMetadata(
            name="sav_mutation",
            title="SAV Mutation Verification & Disambiguation",
            description=(
                "Offline shift-cluster and local-VCF targeted variant FASTA generation "
                "with isobaric PTM vs SAV disambiguation."
            ),
            supported_objectives=("sav_disambiguation", "balanced"),
            supported_actions=("build_variant_fasta", "tune_params"),
            metric_dimensions=("confirmed_sav_count", "disambiguated_sav_count", "variant_proteoform_count"),
        )

    @property
    def metadata(self) -> ProgramMetadata:
        return self._metadata

    def preflight(self, adapter: ToolAdapter, pipeline: PipelineSpec) -> None:
        """Fail closed when *pipeline* declares no SAV-compatible identification analyzer."""
        available: set[str] = set()
        for step in pipeline.steps:
            spec = adapter.get_spec(adapter.resolve_step_tool(step))
            available.update(str(a.analyzer) for a in getattr(spec, "analyzers", ()))
        if available.isdisjoint(_COMPATIBLE_SAV_ANALYZERS):
            raise CapabilityError(
                f"program 'sav_mutation' preflight failed: pipeline {pipeline.pipeline_id!r} "
                f"declares none of compatible analyzers {sorted(_COMPATIBLE_SAV_ANALYZERS)} "
                f"(found {sorted(available)})"
            )

    def action_handlers(
        self,
        adapter: ToolAdapter | None = None,
        request: SearchRequest | None = None,
    ) -> dict[str, ActionHandler]:
        eff_adapter = adapter if adapter is not None else RegistryToolAdapter()
        meta = request.metadata if request is not None else {}
        return {
            "build_variant_fasta": BuildVariantFastaActionHandler(
                eff_adapter,
                max_variants_per_protein=int(meta.get("max_variants_per_protein", self._max_per_protein)),
                max_total_variants=int(meta.get("max_total_variants", self._max_total)),
                max_expansion_ratio=float(meta.get("max_expansion_ratio", self._max_expansion_ratio)),
            ),
            "tune_params": TuneParamsActionHandler(adapter=eff_adapter),
        }

    def extra_parsers(self, request: SearchRequest | None = None) -> dict[str, tuple[ResultParser, ...]]:
        """Mount PTM shift observer and SAV disambiguation parser on compatible ID analyzers."""
        meta = request.metadata if request is not None else {}
        sav_parser = SavDisambiguationParser(
            min_delta_log10_evalue=float(meta.get("min_delta_log10_evalue", self._min_delta_e)),
            min_fragment_support=int(meta.get("min_fragment_support", self._min_frags)),
        )
        ptm_parser = PtmEvidenceParser(min_support=int(meta.get("min_support", 2)))
        return {
            "proteoform_table": (ptm_parser, sav_parser),
            "ic_identification_tables": (sav_parser,),
        }

    def build_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        self.preflight(adapter, request.pipeline)
        return SavMutationPolicy(request=request, variant_table_path=self._variant_table_path)

    def build_fallback_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        self.preflight(adapter, request.pipeline)
        return SavMutationPolicy(request=request, variant_table_path=self._variant_table_path)

    def build_judge(self, request: SearchRequest) -> CascadeJudge:
        if request.objective not in self._metadata.supported_objectives:
            raise ValueError(f"unsupported objective for sav_mutation: {request.objective!r}")
        cfg = SavJudgeConfig(
            max_expansion_ratio=float(request.metadata.get("max_expansion_ratio", self._max_expansion_ratio)),
            min_confirmed_savs=int(request.metadata.get("min_confirmed_savs", 1)),
            min_disambiguated_savs=int(request.metadata.get("min_disambiguated_savs", 0)),
            min_delta_log10_evalue=float(request.metadata.get("min_delta_log10_evalue", self._min_delta_e)),
            min_fragment_support=int(request.metadata.get("min_fragment_support", self._min_frags)),
        )
        return SavDisambiguationJudge(cfg)

    def elite_dimensions(self, request: SearchRequest) -> dict[str, str]:
        dims = {
            "confirmed_sav": "confirmed_sav_count",
            "disambiguated_sav": "disambiguated_sav_count",
            "variant_proteoform": "variant_proteoform_count",
        }
        extra = request.metadata.get("elite_dimensions")
        if isinstance(extra, Mapping):
            for dim, metric in extra.items():
                dims[str(dim)] = str(metric)
        return dims
