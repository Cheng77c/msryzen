"""Confined targeted variant FASTA builder ActionHandler without tool-name hardcoding."""
from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from topdown_agent.path_bounds import PathBoundsError, check_ident, is_device_name
from topdown_agent.runtime.experimentalist import sav_table, variant_fasta
from topdown_agent.service import beneath_io

from ..contracts import Action, BuildVariantFastaAction, EvidenceRecord, PipelineSpec
from ..protocols import ActionContext, ActionResolution, ToolAdapter
from ..service_executor import UnsupportedActionError
from ._sav_judge import DEFAULT_MAX_EXPANSION_RATIO
from ._sav_parser import canonical_accession_keys, read_confined_fasta, serialize_ptm_ambiguities

FASTA_EXTS = (".fasta", ".fa", ".fas")
_SAFE_FASTA_EXTS = frozenset({"fasta", "fa"})

__all__ = ["BuildVariantFastaActionHandler", "FASTA_EXTS"]


def _validate_fasta_output_name(output_name: str) -> str:
    if not isinstance(output_name, str) or not output_name or "\x00" in output_name:
        raise beneath_io.BeneathPathError(f"invalid variant FASTA filename: {output_name!r}")
    if "/" in output_name or "\\" in output_name or output_name.startswith(".") or ".." in output_name:
        raise beneath_io.BeneathPathError(f"unsafe variant FASTA filename: {output_name!r}")
    if is_device_name(output_name):
        raise beneath_io.BeneathPathError(f"device filename refused: {output_name!r}")
    stem, dot, ext = output_name.partition(".")
    if not dot or "." in ext or ext.lower() not in _SAFE_FASTA_EXTS:
        raise beneath_io.BeneathPathError(f"variant FASTA must use .fasta or .fa extension: {output_name!r}")
    try:
        check_ident(stem, what="output_name")
    except PathBoundsError as exc:
        raise beneath_io.BeneathPathError(f"invalid variant FASTA stem: {output_name!r}") from exc
    return output_name


def _dict_to_variant_spec(raw: Mapping[str, Any]) -> variant_fasta.VariantSpec | None:
    acc = str(raw.get("accession") or "").strip()
    if not acc:
        return None
    if raw.get("variant"):
        parsed = variant_fasta._parse_hgvs_variant(str(raw["variant"]))
        return variant_fasta.VariantSpec(acc, *parsed) if parsed is not None else None
    return variant_fasta._build_variant_spec(
        acc, str(raw.get("position", "")), str(raw.get("ref", "")), str(raw.get("alt", "")),
    )


def _format_var_header(base_header: str, spec: variant_fasta.VariantSpec) -> str:
    parts = base_header.split(None, 1)
    token = parts[0]
    desc = f" {parts[1]}" if len(parts) > 1 else ""
    mut = f"{spec.ref}{spec.position}{spec.alt}"
    return f"{token}|VAR_{mut}{desc} [variant {mut}]"


def _render_fasta_text(records: list[tuple[str, str]]) -> str:
    lines: list[str] = []
    for header, seq in records:
        lines.append(f">{header}")
        for start in range(0, len(seq), 60):
            lines.append(seq[start : start + 60])
    return "\n".join(lines) + "\n"


def _step_fasta_params(spec: Any) -> tuple[str, ...]:
    params: list[str] = []
    for fp in getattr(spec, "file_params", ()):
        if getattr(fp, "format", "") == "fasta" and fp.param not in params:
            params.append(str(fp.param))
    for inp in (*getattr(spec, "inputs", ()), *getattr(spec, "input_roles", ())):
        as_val = getattr(inp, "as_", None)
        if isinstance(as_val, str) and as_val.startswith("param:") and getattr(inp, "type", "") == "fasta":
            pname = as_val.split(":", 1)[1]
            if pname not in params:
                params.append(pname)
    return tuple(params)


def _replace_fasta_inputs(
    inputs: tuple[str, ...],
    base_fasta: str,
    variant_fasta_path: str,
) -> tuple[str, ...]:
    base_abs = os.path.abspath(base_fasta)
    replaced = False
    out: list[str] = []
    for item in inputs:
        if item == base_fasta or os.path.abspath(item) == base_abs:
            out.append(variant_fasta_path)
            replaced = True
        else:
            out.append(item)
    if replaced:
        return tuple(out)
    for idx, item in enumerate(out):
        if item.lower().endswith(FASTA_EXTS):
            out[idx] = variant_fasta_path
            return tuple(out)
    return tuple(out)


def _index_fasta_canonical(base_records: list[tuple[str, str]]) -> dict[str, int]:
    index = variant_fasta._index_fasta(base_records)
    for idx, (header, _seq) in enumerate(base_records):
        for key in canonical_accession_keys(header):
            index.setdefault(key, idx)
    return index


def _expand_targeted_records(
    base_records: list[tuple[str, str]],
    specs: list[variant_fasta.VariantSpec],
    per_protein_cap: int,
    total_cap: int,
) -> tuple[list[tuple[str, str]], list[variant_fasta.VariantSpec], int, int, bool]:
    index = _index_fasta_canonical(base_records)
    variant_records: list[tuple[str, str]] = []
    written_specs: list[variant_fasta.VariantSpec] = []
    seen: set[tuple[int, int, str]] = set()
    per_protein: dict[int, int] = {}
    unmatched = mismatch = 0
    truncated = False
    for spec in specs:
        rec_idx = next((index[k] for k in canonical_accession_keys(spec.accession) if k in index), None)
        if rec_idx is None:
            unmatched += 1
            continue
        key = (rec_idx, spec.position, spec.alt)
        if key in seen:
            continue
        base_header, base_seq = base_records[rec_idx]
        mut_seq = variant_fasta._apply_variant(base_seq, spec)
        if mut_seq is None:
            mismatch += 1
            continue
        if len(variant_records) >= total_cap or per_protein.get(rec_idx, 0) >= per_protein_cap:
            truncated = True
            continue
        seen.add(key)
        per_protein[rec_idx] = per_protein.get(rec_idx, 0) + 1
        variant_records.append((_format_var_header(base_header, spec), mut_seq))
        written_specs.append(spec)
    return variant_records, written_specs, unmatched, mismatch, truncated


def _build_fasta_evidence(
    context: ActionContext,
    safe_name: str,
    written_specs: list[variant_fasta.VariantSpec],
    report_meta: Mapping[str, Any],
) -> tuple[EvidenceRecord, ...]:
    artifact_rel = f"trials/{context.trial_id}/{safe_name}" if context.work_dir.parent.name == "trials" else safe_name
    records: list[EvidenceRecord] = [
        EvidenceRecord(
            evidence_id=f"{context.trial_id}:sav_variant_fasta:{safe_name}",
            kind="sav_variant_fasta",
            source_trial_id=context.trial_id,
            payload=dict(report_meta),
            confidence=1.0,
            artifact_rel=artifact_rel,
        )
    ]
    for spec in written_specs:
        delta = sav_table.SAV_DELTA_MASSES[(spec.ref, spec.alt)]
        amb = serialize_ptm_ambiguities(sav_table.match_ptm_ambiguities(delta))
        mut = f"{spec.ref}{spec.position}{spec.alt}"
        records.append(
            EvidenceRecord(
                evidence_id=f"{context.trial_id}:sav_candidate:{spec.accession}:{mut}",
                kind="sav_candidate",
                source_trial_id=context.trial_id,
                payload={
                    "accession": spec.accession,
                    "position": spec.position,
                    "ref": spec.ref,
                    "alt": spec.alt,
                    "mutation": mut,
                    "delta_mass": delta,
                    "ptm_ambiguities": amb,
                },
                confidence=0.65,
                artifact_rel=artifact_rel,
            )
        )
    return tuple(records)


def _replace_pipeline_static_fasta(
    pipeline: PipelineSpec,
    base_fasta: str,
    written_path: str,
    trial_id: str,
) -> PipelineSpec:
    changed = False
    new_steps = []
    for step in pipeline.steps:
        updated = _replace_fasta_inputs(step.static_inputs, base_fasta, written_path)
        if updated != step.static_inputs:
            new_steps.append(replace(step, static_inputs=updated))
            changed = True
        else:
            new_steps.append(step)
    if not changed:
        return pipeline
    return PipelineSpec(
        pipeline_id=f"{pipeline.pipeline_id}__{trial_id}",
        steps=tuple(new_steps),
        description=pipeline.description,
    )


def _bind_fasta_params(
    adapter: ToolAdapter,
    context: ActionContext,
    written_path: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[str, ...]]]:
    merged_cfg = {s: dict(p) for s, p in context.base_config.items()}
    auth_params: dict[str, tuple[str, ...]] = {}
    for step in context.pipeline.steps:
        spec = adapter.get_spec(adapter.resolve_step_tool(step))
        fparams = _step_fasta_params(spec)
        if fparams:
            step_cfg = merged_cfg.setdefault(step.step_id, {})
            for pname in fparams:
                step_cfg[pname] = written_path
            auth_params[step.step_id] = fparams
    return merged_cfg, auth_params


def _parse_variant_dicts(raw_variants: tuple[dict[str, Any], ...]) -> tuple[list[variant_fasta.VariantSpec], int]:
    specs: list[variant_fasta.VariantSpec] = []
    skipped_invalid = 0
    for raw in raw_variants:
        parsed = _dict_to_variant_spec(raw)
        if parsed is None:
            skipped_invalid += 1
        else:
            specs.append(parsed)
    return specs, skipped_invalid


def _write_confined_fasta(context: ActionContext, safe_name: str, fasta_text: str) -> str:
    beneath_io.ensure_root_dir(context.work_dir, anchor=context.workspace_anchor)
    with beneath_io.open_root(context.work_dir, anchor=context.workspace_anchor) as root_fd:
        beneath_io.write_text_atomic(
            root_fd, safe_name, fasta_text, mode=0o600, mkdir_parents=False, sync=True,
        )
    return str(context.work_dir / safe_name)


class BuildVariantFastaActionHandler:
    """Confined ActionHandler generating capped targeted variant FASTAs without tool hardcoding."""

    def __init__(
        self,
        adapter: ToolAdapter,
        *,
        max_variants_per_protein: int = 10,
        max_total_variants: int = 200,
        max_expansion_ratio: float = DEFAULT_MAX_EXPANSION_RATIO,
    ) -> None:
        if max_variants_per_protein < 1 or max_total_variants < 1:
            raise ValueError("max_variants_per_protein and max_total_variants must be >= 1")
        if not math.isfinite(max_expansion_ratio) or max_expansion_ratio <= 1.0:
            raise ValueError(f"max_expansion_ratio must be finite and > 1.0, got {max_expansion_ratio!r}")
        self._adapter = adapter
        self._max_per_protein = max_variants_per_protein
        self._max_total = max_total_variants
        self._max_expansion_ratio = max_expansion_ratio

    def resolve(self, action: Action, context: ActionContext) -> ActionResolution:
        if not isinstance(action, BuildVariantFastaAction):
            raise UnsupportedActionError(f"BuildVariantFastaActionHandler cannot handle {action.kind!r}")
        safe_name = _validate_fasta_output_name(action.output_name)
        base_records = read_confined_fasta(action.base_fasta, anchor=context.workspace_anchor)
        specs, skipped_invalid = _parse_variant_dicts(action.variants)

        base_count = len(base_records)
        max_total_seqs = int(math.floor(round(base_count * self._max_expansion_ratio, 12)))
        total_cap = min(self._max_total, max(0, max_total_seqs - base_count))
        var_recs, written_specs, unmatched, mismatch, truncated = _expand_targeted_records(
            base_records, specs, self._max_per_protein, total_cap,
        )
        written_path = _write_confined_fasta(context, safe_name, _render_fasta_text([*base_records, *var_recs]))
        merged_cfg, auth_params = _bind_fasta_params(self._adapter, context, written_path)
        updated_pipe = _replace_pipeline_static_fasta(
            context.pipeline, action.base_fasta, written_path, context.trial_id,
        )
        new_inputs = _replace_fasta_inputs(context.inputs, action.base_fasta, written_path)
        expansion_ratio = round((base_count + len(var_recs)) / base_count, 6)
        report_meta = {
            "output_name": safe_name, "base_proteins": base_count, "variants_written": len(var_recs),
            "expansion_ratio": expansion_ratio, "truncated_by_cap": truncated,
            "target_accessions": sorted({sp.accession for sp in written_specs}),
            "skipped_unmatched_protein": unmatched, "skipped_ref_mismatch": mismatch,
            "skipped_invalid": skipped_invalid,
        }
        extra_metrics = {
            "base_proteins": float(base_count), "variants_written": float(len(var_recs)),
            "expansion_ratio": float(expansion_ratio), "truncated_by_cap": 1.0 if truncated else 0.0,
        }
        return ActionResolution(
            config=merged_cfg, pipeline=updated_pipe, authorized_file_params=auth_params,
            inputs=new_inputs, extra_metrics=extra_metrics,
            extra_evidence=_build_fasta_evidence(context, safe_name, written_specs, report_meta),
        )
