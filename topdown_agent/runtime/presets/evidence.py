"""Evidence eligibility gates and dual-channel metric extraction for presets (L11)."""
from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from topdown_agent.analysis.run_features import extract_run_features
from topdown_agent.common.timeutil import utcnow
from topdown_agent.path_bounds import PathBoundsError, check_ident, is_within_nofollow
from topdown_agent.runtime import templates_user

PresetEvidenceSource = Literal["autosearch", "workflow_run"]
PresetValidationKind = Literal["holdout", "workflow_completed"]

NO_CONSTRAINT_LABEL = "无约束口径"
VALID_EVIDENCE_SOURCES = frozenset({"autosearch", "workflow_run"})
VALID_VALIDATIONS = frozenset({"holdout", "workflow_completed"})
_DATA_FEATURE_KEYS = ("instrument_class", "ptm_mode", "spectra_bucket")
_META_FACT_KEYS = frozenset({"facts_status", "schema", "non_default_params"})


class PresetError(Exception):
    """Structured error carrying an uppercase preset error code and next step."""

    def __init__(self, code: str, message: str, next_step: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.next_step = next_step


@dataclass(frozen=True)
class PresetMetric:
    """One verified metric value with an explicit constraint or explicit null."""

    id: str
    value: int | float
    constraint: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize preserving an explicit null constraint when unconstrained."""
        con = dict(self.constraint) if isinstance(self.constraint, Mapping) else None
        return {"id": self.id, "value": self.value, "constraint": con}

    def format_constraint(self) -> str:
        """Render a concise human-readable constraint label or the unconstrained marker."""
        if not isinstance(self.constraint, Mapping) or not self.constraint:
            return NO_CONSTRAINT_LABEL
        fdr = self.constraint.get("fdr")
        level = self.constraint.get("level")
        if _is_number(fdr):
            pct = f"{float(fdr) * 100:g}% FDR"
            return f"{pct} ({level})" if level else pct
        return ", ".join(f"{k}={v}" for k, v in self.constraint.items())


@dataclass(frozen=True)
class PresetEvidence:
    """Mandatory run-backed provenance attached to every issued preset or template."""

    source: PresetEvidenceSource
    run_id: str
    thread_id: str
    verified_at: str
    validation: PresetValidationKind
    metrics: tuple[PresetMetric, ...]
    heldout_paired: dict[str, Any] | None = None
    data_features: dict[str, str | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a YAML/JSON-safe dictionary."""
        out: dict[str, Any] = {
            "source": self.source,
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "verified_at": self.verified_at,
            "validation": self.validation,
            "metrics": [m.to_dict() for m in self.metrics],
        }
        if self.heldout_paired is not None:
            out["heldout_paired"] = dict(self.heldout_paired)
        if self.data_features:
            out["data_features"] = {k: v for k, v in self.data_features.items() if v is not None}
        return out


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_valid_fdr(value: Any) -> bool:
    return _is_number(value) and 0.0 <= float(value) <= 1.0


def _validated_constraint(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    if "fdr" in raw and not _is_valid_fdr(raw["fdr"]):
        return None
    return dict(raw)


def _workspace_matches(expected_ws: str | Path, row_ws: Any) -> bool:
    """The run's workspace (or, for a stored run, its outputs dir) is the expected workspace or lies under it."""
    if not isinstance(row_ws, str) or not row_ws.strip():
        return False
    return is_within_nofollow(expected_ws, row_ws, allow_root=True)


def _node_field(node: Any, key: str, default: Any = None) -> Any:
    return node.get(key, default) if isinstance(node, Mapping) else getattr(node, key, default)


def _filter_data_features(raw: Any) -> dict[str, str | None]:
    if not isinstance(raw, Mapping):
        return {}
    return {k: str(raw[k]) for k in _DATA_FEATURE_KEYS if isinstance(raw.get(k), str) and raw[k].strip()}


def evaluate_autosearch_eligibility(
    run_row: Mapping[str, Any] | None,
    results: Mapping[str, Any] | None,
    *,
    workspace_root: str | Path | None = None,
) -> tuple[bool, str | None]:
    """Check all 6 joint AutoSearch preset issuance conditions."""
    if not isinstance(run_row, Mapping):
        return False, "AutoSearch run record not found"
    if run_row.get("state") != "COMPLETED":
        return False, f"run state is {run_row.get('state') or 'unknown'}, expected COMPLETED"
    if workspace_root is None:
        return False, "no workspace selected: the run cannot be matched to a workspace"
    row_ws = run_row.get("ws_abs") or run_row.get("workspace_root") or run_row.get("outputs_dir")
    if isinstance(row_ws, str) and row_ws.strip() and not os.path.isabs(row_ws):
        return False, "run location is a relative path, so it cannot be matched to a workspace"
    if not _workspace_matches(workspace_root, row_ws):
        return False, "run does not belong to the current workspace"
    if not isinstance(results, Mapping):
        return False, "run results are unavailable"
    ver = results.get("verification")
    if not isinstance(ver, Mapping):
        return False, "verification summary is missing"
    return _check_verification_conditions(run_row, results, ver)


def _check_verification_conditions(
    run_row: Mapping[str, Any],
    results: Mapping[str, Any],
    ver: Mapping[str, Any],
) -> tuple[bool, str | None]:
    if ver.get("decision") != "tuned":
        return False, f"verification decision is {ver.get('decision')!r}, expected 'tuned'"
    if ver.get("validation") != "holdout":
        return False, f"validation is {ver.get('validation')!r}, holdout verification is required"
    if ver.get("heldout_resolvable") is not True:
        return False, "held-out comparison is not resolvable"
    if ver.get("suspect"):
        return False, "held-out gain was flagged as suspect"
    if run_row.get("comparability_uncertain"):
        return False, "run comparability is uncertain"
    adopted = results.get("adopted_config")
    if not isinstance(adopted, Mapping) or not adopted:
        return False, "adopted_config is empty"
    return True, None


def attach_autosearch_eligibility(
    run_row: Mapping[str, Any] | None,
    results: dict[str, Any] | None,
    *,
    workspace_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Attach preset_eligible and preset_ineligible_reason to an AutoSearch results payload."""
    if results is None:
        return None
    eligible, reason = evaluate_autosearch_eligibility(run_row, results, workspace_root=workspace_root)
    return {**results, "preset_eligible": eligible, "preset_ineligible_reason": reason}


def _extract_autosearch_pfm(results: Mapping[str, Any], ver: Mapping[str, Any]) -> int | float:
    final = results.get("final")
    if isinstance(final, Mapping) and _is_number(final.get("pfm")):
        return final["pfm"]
    if _is_number(ver.get("incumbent_heldout")):
        return ver["incumbent_heldout"]
    best = results.get("best_metric_values")
    if isinstance(best, Mapping) and _is_number(best.get("proteoform_pass_count")):
        return best["proteoform_pass_count"]
    raise PresetError(
        "EVIDENCE_NOT_ELIGIBLE",
        "AutoSearch run is missing a numeric proteoform count metric.",
        "Only completed holdout-verified AutoSearch runs with measured proteoform counts may be issued.",
    )


def extract_autosearch_evidence(
    run_row: Mapping[str, Any] | None,
    results: Mapping[str, Any] | None,
    *,
    workspace_root: str | Path | None = None,
) -> PresetEvidence:
    """Validate all 6 AutoSearch conditions and build a PresetEvidence record."""
    ok, reason = evaluate_autosearch_eligibility(run_row, results, workspace_root=workspace_root)
    if not ok or run_row is None or results is None:
        raise PresetError(
            "EVIDENCE_NOT_ELIGIBLE",
            f"AutoSearch run is not eligible for preset issuance: {reason}.",
            "Complete a holdout-verified AutoSearch run with decision='tuned' before issuing a preset.",
        )
    ver = results["verification"]
    paired = ver.get("heldout_paired")
    if not isinstance(paired, Mapping) or not all(_is_number(paired.get(k)) for k in ("gained", "lost", "p_gain")):
        raise PresetError(
            "EVIDENCE_NOT_ELIGIBLE",
            "AutoSearch run is missing valid heldout_paired statistics (gained, lost, p_gain).",
            "Re-run holdout verification before issuing a preset.",
        )
    try:
        run_id = check_ident(str(run_row.get("run_id") or results.get("run_id") or ""), "run_id")
    except PathBoundsError as exc:
        raise PresetError("EVIDENCE_NOT_ELIGIBLE", f"Invalid run_id: {exc}", "Use a valid run_id.") from exc
    pfm = _extract_autosearch_pfm(results, ver)
    return PresetEvidence(
        source="autosearch",
        run_id=run_id,
        thread_id=str(run_row.get("thread_id") or ""),
        verified_at=str(run_row.get("finished_at") or utcnow()),
        validation="holdout",
        metrics=(PresetMetric(id="proteoform_pass_count", value=pfm, constraint={"fdr": 0.01, "level": "proteoform"}),),
        heldout_paired={
            "gained": paired["gained"],
            "lost": paired["lost"],
            "p_gain": paired["p_gain"],
        },
        data_features=_filter_data_features(results.get("data_features")),
    )


def _latest_nodes_by_step(
    nodes: Iterable[Any],
    summaries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    node_list = list(nodes)
    by_id = {str(nid): n for n in node_list if (nid := _node_field(n, "node_id"))}
    by_step: dict[str, Any] = {}
    for sid, summary in summaries.items():
        nid = str(summary.get("node_id") or "")
        if nid and nid in by_id:
            by_step[sid] = by_id[nid]
    for node in node_list:
        meta = _node_field(node, "metadata") or {}
        wf_sid = meta.get("workflow_step_id") if isinstance(meta, Mapping) else ""
        step_id = str(wf_sid or _node_field(node, "step_id") or "")
        if step_id and step_id not in by_step:
            by_step[step_id] = node
    return by_step


def _analysis_metrics_of(meta: Mapping[str, Any]) -> tuple[list[PresetMetric], list[PresetMetric]]:
    analysis = meta.get("analysis")
    raw_metrics = analysis.get("metrics") if isinstance(analysis, Mapping) else None
    if not isinstance(raw_metrics, list):
        return [], []
    constrained: list[PresetMetric] = []
    unconstrained: list[PresetMetric] = []
    for item in raw_metrics:
        if not isinstance(item, Mapping) or not isinstance(item.get("id"), str) or not _is_number(item.get("value")):
            continue
        con = _validated_constraint(item.get("constraint"))
        metric = PresetMetric(id=item["id"], value=item["value"], constraint=con)
        (constrained if metric.constraint is not None else unconstrained).append(metric)
    return constrained, unconstrained


def _fact_numeric_value(entry: Mapping[str, Any]) -> int | float | None:
    for field_name in ("count", "target_at_q", "rows", "proteins"):
        val = entry.get(field_name)
        if _is_number(val):
            return val
    return None


def _fact_metrics_of(meta: Mapping[str, Any]) -> tuple[list[PresetMetric], list[PresetMetric]]:
    execution = meta.get("execution")
    facts = execution.get("facts") if isinstance(execution, Mapping) else None
    if not isinstance(facts, Mapping):
        return [], []
    constrained: list[PresetMetric] = []
    unconstrained: list[PresetMetric] = []
    for key, entry in facts.items():
        if key in _META_FACT_KEYS or not isinstance(entry, Mapping):
            continue
        val = _fact_numeric_value(entry)
        if val is None:
            continue
        fdr = entry.get("fdr") if entry.get("fdr") is not None else entry.get("q_threshold")
        if entry.get("scope") == "fdr_filtered" and _is_valid_fdr(fdr):
            level = str(entry.get("level") or key)
            con = {"scope": "fdr_filtered", "fdr": float(fdr), "level": level}
            constrained.append(PresetMetric(id=str(key), value=val, constraint=con))
        else:
            unconstrained.append(PresetMetric(id=str(key), value=val, constraint=None))
    return constrained, unconstrained


def _collect_workflow_metrics_and_features(
    step_ids: list[str],
    nodes_by_step: Mapping[str, Any],
) -> tuple[tuple[PresetMetric, ...], dict[str, str | None], bool]:
    constrained: list[PresetMetric] = []
    unconstrained: list[PresetMetric] = []
    features: dict[str, str | None] = {}
    has_analysis_metrics = False
    for sid in step_ids:
        meta = _node_field(nodes_by_step[sid], "metadata") or {}
        if not isinstance(meta, Mapping):
            continue
        c1, u1 = _analysis_metrics_of(meta)
        c2, u2 = _fact_metrics_of(meta)
        has_analysis_metrics = has_analysis_metrics or bool(c1 or u1)
        constrained.extend(c1)
        constrained.extend(c2)
        unconstrained.extend(u1)
        unconstrained.extend(u2)
        extracted = extract_run_features(meta.get("analysis"))
        for k, v in extracted.items():
            if v is not None and k not in features:
                features[k] = v
    chosen = constrained if constrained else unconstrained
    return tuple(chosen), features, has_analysis_metrics


def _resolve_workflow_run_id(
    tab: Mapping[str, Any],
    step_ids: list[str],
    nodes_by_step: Mapping[str, Any],
    run_id: str,
) -> str:
    candidate = run_id or str(tab.get("last_job_group_id") or "")
    if not candidate:
        first = nodes_by_step[step_ids[0]]
        candidate = str(_node_field(first, "job_group_id") or _node_field(first, "node_id") or "")
    try:
        return check_ident(candidate, "run_id")
    except PathBoundsError as exc:
        raise PresetError(
            "EVIDENCE_NOT_ELIGIBLE",
            f"Workflow run is missing a valid run_id: {exc}",
            "Run the workflow and pass a valid job_group_id or node_id.",
        ) from exc


def _run_upstream(node: Any) -> list[str]:
    ids = _node_field(node, "parent_node_ids") or [_node_field(node, "parent_node_id")]
    return [str(i) for i in ids if i]


def _bindings_match(step: Mapping[str, Any], node: Any) -> bool:
    """Explicit input bindings and the map_over axis now on the canvas equal those the run recorded."""
    meta = _node_field(node, "metadata") or {}
    now = {r: {"from": s["from"], **({"sample_keys": list(s["sample_keys"])} if "sample_keys" in s else {})}
           for r, s in (step.get("inputs") or {}).items() if isinstance(s, Mapping) and s.get("from")}
    return ((meta.get("input_bindings") or {}) == now
            and (meta.get("map_over") or None) == (step.get("map_over") or None))


def _step_groups(nodes: Iterable[Any]) -> dict[str, list[Any]]:
    """The run node of each step id, one per shard (``step[shard]``) for a fanned-out step."""
    labels: dict[str, Any] = {}
    for node in nodes:
        meta = _node_field(node, "metadata") or {}
        label = str((meta.get("workflow_step_id") if isinstance(meta, Mapping) else "")
                    or _node_field(node, "step_id") or "")
        if label and (label not in labels or _node_field(labels[label], "status") != "COMPLETED"):
            labels[label] = node
    groups: dict[str, list[Any]] = {}
    for label, node in sorted(labels.items()):
        groups.setdefault(label.partition("[")[0], []).append(node)
    return groups


def _run_shape(node: Any, step_of: Mapping[str, str]) -> tuple[Any, ...]:
    """What a shard ran with, which every shard of one step must share."""
    meta = _node_field(node, "metadata") or {}
    ran = _node_field(node, "params")
    return (str(_node_field(node, "tool") or ""), dict(ran) if isinstance(ran, Mapping) else {},
            {step_of[p] for p in _run_upstream(node) if p in step_of},
            meta.get("input_bindings") or {}, meta.get("map_over") or None)


def _graph_matches_run(tab: Mapping[str, Any], groups: Mapping[str, list[Any]]) -> bool:
    """True when each step's run nodes (all shards) used the tool, params, upstream steps, explicit input
    bindings and map_over axis now on the tab, and the shards of a step agree with each other."""
    step_of = {str(_node_field(n, "node_id")): sid for sid, ns in groups.items() for n in ns}
    for step in tab.get("steps") or []:
        if not isinstance(step, Mapping) or not step.get("step_id"):
            continue
        sid = str(step["step_id"])
        shapes = [_run_shape(n, step_of) for n in groups.get(sid) or []]
        if not shapes or any(shape != shapes[0] for shape in shapes):
            return False
        tool, ran, upstream, _, _ = shapes[0]
        if tool != str(step.get("tool") or "") or any(
                k not in ran or ran[k] != v for k, v in (step.get("params") or {}).items()):
            return False
        now = {str(e.get("from")) for e in tab.get("edges") or [] if isinstance(e, Mapping) and e.get("to") == sid}
        if now != upstream or not _bindings_match(step, groups[sid][0]):
            return False
    return True


def extract_workflow_evidence(
    tab: Mapping[str, Any],
    nodes: Iterable[Any],
    *,
    run_id: str = "",
    thread_id: str = "",
) -> PresetEvidence:
    """Verify full-step workflow completion and extract dual-channel evidence metrics."""
    node_list = list(nodes)
    summaries = templates_user.summarise_nodes(node_list)
    ok, reason = templates_user.run_outcome(tab, summaries)
    step_ids = [str(s["step_id"]) for s in (tab.get("steps") or []) if isinstance(s, Mapping) and s.get("step_id")]
    nodes_by_step = _latest_nodes_by_step(node_list, summaries)
    all_completed = bool(step_ids) and all(
        sid in summaries and summaries[sid].get("status") == "COMPLETED" and sid in nodes_by_step for sid in step_ids
    )
    if not all_completed:
        raise PresetError(
            "EVIDENCE_NOT_ELIGIBLE",
            f"Workflow is not eligible for template issuance: {reason}.",
            "Ensure every workflow step finished with status COMPLETED before saving as a template.",
        )
    if not _graph_matches_run(tab, _step_groups(node_list)):
        raise PresetError(
            "EVIDENCE_NOT_ELIGIBLE",
            "Workflow evidence does not match the current graph: a step's tool, params, edges, "
            "input binding or map_over changed after the run.",
            "Re-run the edited workflow to completion before saving it as a template.",
        )
    metrics, features, has_analysis = _collect_workflow_metrics_and_features(step_ids, nodes_by_step)
    if not ok and not has_analysis:
        raise PresetError(
            "EVIDENCE_NOT_ELIGIBLE",
            f"Workflow is not eligible for template issuance: {reason}.",
            "Run the workflow to produce non-empty facts or analysis metrics before saving.",
        )
    finished_times = [str(_node_field(nodes_by_step[sid], "finished_at") or "") for sid in step_ids]
    verified_at = max((t for t in finished_times if t), default=utcnow())
    return PresetEvidence(
        source="workflow_run",
        run_id=_resolve_workflow_run_id(tab, step_ids, nodes_by_step, run_id),
        thread_id=thread_id or str(tab.get("thread_id") or ""),
        verified_at=verified_at,
        validation="workflow_completed",
        metrics=metrics,
        heldout_paired=None,
        data_features=features,
    )


def _parse_metric(raw: Any) -> PresetMetric | None:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("id"), str) or not raw["id"].strip():
        return None
    val = raw.get("value")
    if not _is_number(val):
        return None
    con = raw.get("constraint")
    if con is not None:
        if not isinstance(con, Mapping):
            return None
        if "fdr" in con and not _is_valid_fdr(con["fdr"]):
            return None
    return PresetMetric(id=raw["id"].strip(), value=val, constraint=dict(con) if isinstance(con, Mapping) else None)


def parse_evidence(raw: Any) -> PresetEvidence | None:
    """Parse and structurally validate an evidence mapping loaded from disk."""
    if not isinstance(raw, Mapping):
        return None
    source, validation = raw.get("source"), raw.get("validation")
    if source not in VALID_EVIDENCE_SOURCES or validation not in VALID_VALIDATIONS:
        return None
    try:
        run_id = check_ident(raw.get("run_id"), "run_id")
    except PathBoundsError:
        return None
    verified_at = raw.get("verified_at")
    if not isinstance(verified_at, str) or not verified_at.strip():
        return None
    raw_metrics = raw.get("metrics")
    if not isinstance(raw_metrics, list):
        return None
    metrics = [_parse_metric(item) for item in raw_metrics]
    if any(m is None for m in metrics):
        return None
    paired = raw.get("heldout_paired")
    if source == "autosearch" and not isinstance(paired, Mapping):
        return None
    if paired is not None and not isinstance(paired, Mapping):
        return None
    return PresetEvidence(
        source=source,
        run_id=run_id,
        thread_id=str(raw.get("thread_id") or ""),
        verified_at=verified_at.strip(),
        validation=validation,
        metrics=tuple(m for m in metrics if m is not None),
        heldout_paired=dict(paired) if isinstance(paired, Mapping) else None,
        data_features=_filter_data_features(raw.get("data_features")),
    )


__all__ = [
    "NO_CONSTRAINT_LABEL",
    "PresetError",
    "PresetEvidence",
    "PresetEvidenceSource",
    "PresetMetric",
    "PresetValidationKind",
    "VALID_EVIDENCE_SOURCES",
    "VALID_VALIDATIONS",
    "attach_autosearch_eligibility",
    "evaluate_autosearch_eligibility",
    "extract_autosearch_evidence",
    "extract_workflow_evidence",
    "parse_evidence",
]
