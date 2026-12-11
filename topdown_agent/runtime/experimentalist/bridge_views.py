"""Read-side panel views and abort-reason helpers for sweep runs."""
from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io

from .checkpoint import CheckpointManager

logger = logging.getLogger(__name__)

ABORT_REASON_FILE = "abort_reason.json"
DEFAULT_ABORT_REASON = "外部取消"

#: Stage order of a round (factory.build_stages); recorded names outside it are appended.
CYCLE_STAGES = ("gap", "hypothesize", "design", "acquire", "execute", "reflect")


def _write_abort_reason(outputs_dir: Path, reason: str | None) -> None:
    try:
        beneath_io.ensure_root_dir(outputs_dir)
        payload = json.dumps(
            {"reason": (reason or "").strip() or DEFAULT_ABORT_REASON,
             "at": datetime.now(UTC).isoformat()},
            ensure_ascii=False,
        )
        beneath_io.write_text_atomic(outputs_dir, ABORT_REASON_FILE, payload, mkdir_parents=False)
    except (OSError, beneath_io.BeneathPathError):
        logger.warning("could not record the abort reason in %s", outputs_dir, exc_info=True)


def _read_abort_reason(outputs_dir: Path) -> str | None:
    data = _read_json_file(outputs_dir / ABORT_REASON_FILE)
    return str(data["reason"]) if isinstance(data, dict) and data.get("reason") else None


# ── read-side views for the panel (sync; called via asyncio.to_thread) ──────

def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    try:
        root, rel = run_io.beneath_loc(path)
        d = yaml.safe_load(run_io.read_text_beneath(root, rel))
    except (OSError, ValueError, yaml.YAMLError, beneath_io.BeneathPathError):
        return {}
    return d if isinstance(d, dict) else {}


def _read_json_file(path: Path) -> Any:
    try:
        root, rel = run_io.beneath_loc(path)
        return json.loads(run_io.read_text_beneath(root, rel))
    except (OSError, ValueError, beneath_io.BeneathPathError):
        return None


def _load_latest_safe(outputs_dir: Path) -> Any:
    try:
        return CheckpointManager(outputs_dir).load_latest()
    except (OSError, ValueError, beneath_io.BeneathPathError):
        return None


def _load_world_state_safe(outputs_dir: Path) -> Any:
    from topdown_agent.runtime.search_harness.world_state import WorldState

    try:
        if not WorldState.checkpoint_exists(outputs_dir, "checkpoint.json"):
            return None
        return WorldState.load_checkpoint(outputs_dir, "checkpoint.json")
    except (OSError, ValueError, beneath_io.BeneathPathError):
        return None


def _read_harness_report_safe(outputs_dir: Path) -> dict[str, Any] | None:
    data = _read_json_file(outputs_dir / "harness_report.json")
    return data if isinstance(data, dict) else None


def _program_metadata_dict(
    program_name: str | None,
    *,
    custom_phases: Any = None,
    fallback_meta: Any = None,
) -> dict[str, Any] | None:
    if program_name:
        from topdown_agent.runtime.search_harness.registry import default_registry

        try:
            return default_registry().get(program_name).metadata.to_dict()
        except KeyError:
            pass
    if isinstance(custom_phases, list) and custom_phases:
        from topdown_agent.runtime.search_harness.custom_phases import build_custom_phases_metadata

        try:
            return build_custom_phases_metadata(custom_phases).to_dict()
        except (ValueError, KeyError):
            pass
    return dict(fallback_meta) if isinstance(fallback_meta, dict) else None


def _v2_primary_metric_key(ws: Any) -> str:
    trials = ws.query_trials()
    for key in ("proteoform_pass_count", "prsm_pass_count", "confirmed_sav_count", "primary"):
        if any(key in t.metrics for t in trials):
            return key
    for t in trials:
        if t.metrics:
            return next(iter(t.metrics))
    return "proteoform_pass_count"


def _v2_metric_summary(ws: Any) -> dict[str, Any]:
    if ws is None:
        return {}
    key = _v2_primary_metric_key(ws)
    base = ws.get_trial(ws.baseline_id)
    inc = ws.get_trial(ws.incumbent_id)
    base_val = base.metrics.get(key) if base is not None else None
    best_val = inc.metrics.get(key) if inc is not None else None
    trajectory: list[float] = []
    running_best: float | None = None
    for t in ws.query_trials(split="selection"):
        val = t.metrics.get(key)
        if val is None:
            continue
        fval = float(val)
        running_best = fval if running_best is None else max(running_best, fval)
        trajectory.append(running_best)
    if best_val is None and running_best is not None:
        best_val = running_best
    return {
        "baseline_pfm": base_val,
        "best_pfm": best_val,
        "trajectory_proteoform_pass_count": trajectory,
    }


def _v2_fields(
    cfg: dict[str, Any],
    results: dict[str, Any],
    ws: Any,
    report: dict[str, Any] | None,
) -> dict[str, Any]:
    custom_phases = cfg.get("phases") or results.get("phases")
    prog_name = (
        getattr(ws, "program_name", None)
        or (report or {}).get("program_name")
        or results.get("program_name")
        or cfg.get("program_name")
        or ("custom_phases" if custom_phases else None)
    )
    is_v2 = bool(
        ws is not None
        or report is not None
        or cfg.get("harness") == "v2"
        or results.get("harness") == "v2"
        or prog_name
        or cfg.get("pipeline")
        or cfg.get("template")
        or custom_phases
    )
    if not is_v2:
        return {}
    elites = ws.elites if ws is not None else dict((report or results).get("elites") or {})
    ev_count = len(ws.evidence.all_records()) if ws is not None else int((report or results).get("evidence_count") or 0)
    phase = ws.phase if ws is not None else str(results.get("phase") or "")
    completed = list(ws.completed_phases) if ws is not None else list(results.get("completed_phases") or ())
    meta = _program_metadata_dict(
        prog_name, custom_phases=custom_phases, fallback_meta=results.get("program_metadata"),
    )
    return {
        "harness": "v2",
        "program_name": prog_name,
        "program_metadata": meta,
        "phase": phase,
        "completed_phases": completed,
        "elites": elites,
        "evidence_count": ev_count,
    }


def _v2_objective(
    raw_obj: Any,
    program_name: str | None,
    *,
    program_metadata: dict[str, Any] | None = None,
) -> str | None:
    if raw_obj is None:
        return None
    norm = str(raw_obj).strip().casefold()
    meta = program_metadata or (_program_metadata_dict(program_name) if program_name else None)
    if meta and norm in meta.get("supported_objectives", ()):
        return norm
    from .objective import parse_objective

    try:
        return parse_objective(raw_obj)
    except ValueError:
        return norm or None


def _world_state_view(outputs_dir: Path) -> dict[str, Any] | None:
    ws = _load_world_state_safe(outputs_dir)
    if ws is None:
        return None
    cfg = _load_yaml(outputs_dir / "config.yaml")
    res = _read_json_file(outputs_dir / "results.json")
    res_d = res if isinstance(res, dict) else {}
    doc = ws.to_dict()
    doc["harness"] = "v2"
    doc["program_metadata"] = _program_metadata_dict(
        ws.program_name,
        custom_phases=cfg.get("phases") or res_d.get("phases"),
        fallback_meta=res_d.get("program_metadata"),
    )
    doc["evidence_count"] = len(ws.evidence.all_records())
    return doc


def _evidence_view(outputs_dir: Path, kind: str | None = None) -> dict[str, Any] | None:
    ws = _load_world_state_safe(outputs_dir)
    if ws is None:
        return None
    all_records = ws.evidence.all_records()
    by_kind = dict(sorted(Counter(r.kind for r in all_records).items()))
    selected = ws.evidence.by_kind(kind) if kind else all_records
    rows = [
        {
            "evidence_id": rec.evidence_id,
            "kind": rec.kind,
            "source_trial_id": rec.source_trial_id,
            "confidence": rec.confidence,
            "artifact_rel": rec.artifact_rel,
            "payload": dict(rec.payload),
        }
        for rec in selected
    ]
    return {
        "run_id": ws.run_id,
        "program_name": ws.program_name,
        "kind_filter": kind,
        "count": len(rows),
        "total_count": len(all_records),
        "by_kind": by_kind,
        "evidence": rows,
    }


def _v2_results_enrichment(outputs_dir: Path, results: dict[str, Any]) -> dict[str, Any]:
    ws = _load_world_state_safe(outputs_dir)
    report = _read_harness_report_safe(outputs_dir)
    cfg = _load_yaml(outputs_dir / "config.yaml")
    extra = _v2_fields(cfg, results, ws, report)
    if not extra:
        return results
    merged = {**extra, **results}
    if not merged.get("program_metadata") and (merged.get("program_name") or merged.get("phases")):
        merged["program_metadata"] = _program_metadata_dict(
            merged.get("program_name"),
            custom_phases=cfg.get("phases") or merged.get("phases"),
        )
    if not merged.get("stop_reason") and report and report.get("stop_reason"):
        merged["stop_reason"] = report["stop_reason"]
    return merged


def _overview_trial_metrics(st: Any, verification: dict[str, Any]) -> dict[str, Any]:
    baseline_pfm = baseline_named = incumbent_named = None
    if st is not None and getattr(st, "trials", None):
        from .trials import Ledger, resolved_named_ptm_count

        led = Ledger(st.trials)
        if getattr(st, "baseline_id", None) and (b := led.get(st.baseline_id)) is not None:
            baseline_pfm, baseline_named = b.pfm, resolved_named_ptm_count(b)
        if getattr(st, "incumbent_id", None) and (inc := led.get(st.incumbent_id)) is not None:
            incumbent_named = resolved_named_ptm_count(inc)
    if baseline_named is None:
        baseline_named = verification.get("baseline_selection_named_ptm")
    if incumbent_named is None:
        incumbent_named = verification.get("incumbent_selection_named_ptm")
    return {
        "baseline_pfm": baseline_pfm,
        "baseline_named_ptm": baseline_named,
        "incumbent_named_ptm": incumbent_named,
        "adopted_by": verification.get("adopted_by"),
        "heldout_paired": verification.get("heldout_paired"),
        "heldout_annotation_paired": verification.get("heldout_annotation_paired"),
    }


def _run_overview(outputs_dir: Path, st: Any) -> dict[str, Any]:
    """Mode, objective, goal, budget, engine-3, and Search Harness v2 summary fields."""
    from .config import infer_mode

    cfg = _load_yaml(outputs_dir / "config.yaml")
    goal = ((cfg.get("goal") or {}).get("threshold")) if isinstance(cfg.get("goal"), dict) else None
    budget = cfg.get("budget") if isinstance(cfg.get("budget"), dict) else {}
    results = _read_json_file(outputs_dir / "results.json")
    results = results if isinstance(results, dict) else {}
    verification = results.get("verification") or (getattr(st, "verification", None) if st else {}) or {}
    ws = _load_world_state_safe(outputs_dir) if st is None else None
    report = _read_harness_report_safe(outputs_dir)
    v2 = _v2_fields(cfg, results, ws, report)
    v2_metrics = _v2_metric_summary(ws)
    raw_obj = cfg.get("objective") or results.get("objective") or verification.get("objective")
    objective = (
        _v2_objective(raw_obj, v2.get("program_name"), program_metadata=v2.get("program_metadata"))
        if (cfg or results or verification) else None
    )
    metrics = _overview_trial_metrics(st, verification)
    if v2_metrics.get("baseline_pfm") is not None and metrics.get("baseline_pfm") is None:
        metrics["baseline_pfm"] = v2_metrics["baseline_pfm"]
    stop_reason = _stop_reason(outputs_dir, results) or (report or {}).get("stop_reason")
    baseline_id = getattr(st, "baseline_id", None) if st is not None else getattr(ws, "baseline_id", None)
    incumbent_id = getattr(st, "incumbent_id", None) if st is not None else getattr(ws, "incumbent_id", None)
    out = {
        "mode": infer_mode(cfg) if cfg else None,
        "objective": objective,
        "validation": cfg.get("validation") or ("holdout" if cfg.get("mode") else None),
        "goal": goal,
        "budget": {
            "max_cpu_hours": budget.get("max_cpu_hours"),
            "max_wall_clock_hours": budget.get("max_wall_clock_hours"),
            "max_cycles": budget.get("max_cycles"),
        },
        "engine": getattr(st, "engine", None) if st is not None else None,
        "cpu_hours_used": round(st.cpu_hours_used, 4) if st is not None else None,
        "wall_clock": _wall_clock_overview(cfg, budget, st),
        "scheduler": (st.scheduler or None) if st is not None else None,
        "baseline_id": baseline_id,
        "incumbent_id": incumbent_id,
        **metrics,
        "depth_gate_tripped": bool(getattr(st, "depth_gate_tripped", False)) if st else False,
        "stop_reason": stop_reason,
        "outcome_note": results.get("outcome_note"),
        "failure_reason": verification.get("reason") if verification.get("decision") == "error" else None,
        "stage_diagnostics": _stage_resource_records(outputs_dir),
        "decision": (results.get("verification") or {}).get("decision") or results.get("decision"),
        "final_pfm": (results.get("final") or {}).get("pfm"),
        **({"low_depth_exploratory": True} if verification.get("low_depth_exploratory") is True else {}),
        **v2_metrics,
        **v2,
    }
    return out


def _stop_reason(outputs_dir: Path, results: dict[str, Any]) -> str | None:
    """The controller's own reason; a cancel from outside leaves none (or only the bare
    ``user_requested``), so the recorded cancel reason fills in."""
    reason = results.get("stop_reason")
    if reason and reason != "user_requested":
        return reason
    return _read_abort_reason(outputs_dir) or reason


def _wall_clock_overview(cfg: dict[str, Any], budget: dict[str, Any], st: Any) -> dict[str, Any] | None:
    """Wall hours used / left and the extrapolation, as of the last completed cycle."""
    max_wall = budget.get("max_wall_clock_hours")
    if st is None or max_wall is None:
        return None
    from .controller import verification_estimate_hours, wall_clock_view

    verify = verification_estimate_hours(
        st, validation=cfg.get("validation") or "holdout",
        final_full_run=bool(cfg.get("final_full_run", True)))
    return wall_clock_view(st, max_wall_hours=float(max_wall), verify_hours=verify)


def _read_diagnostics_tail(stream: Any) -> list[Any]:
    stream.seek(0, 2)
    stream.seek(max(0, stream.tell() - 65536))
    recent = []
    for line in stream.read().splitlines():
        try:
            recent.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            continue
    return recent


def _stage_resource_records(outputs_dir: Path) -> dict[str, Any]:
    path = outputs_dir / "stage-diagnostics.jsonl"
    recent = []
    try:
        with run_io.open_read_stream(outputs_dir, "stage-diagnostics.jsonl", binary=True) as stream:
            recent = _read_diagnostics_tail(stream)
    except (OSError, beneath_io.BeneathPathError):
        pass
    return {"path": str(path), "recent": recent[-8:]}


def _collect_cycle_work_dirs(stream: Any, marker: str) -> set[str]:
    seen: set[str] = set()
    for line in stream:
        try:
            work = json.loads(line).get("work_dir")
        except (ValueError, UnicodeDecodeError, AttributeError):
            continue
        if isinstance(work, str) and marker in work.replace("\\", "/").split("/"):
            seen.add(work)
    return seen


def _cycle_trials_done(outputs_dir: Path, cycle_id: int) -> int:
    """Distinct proposal directories of one round that a tool has finished in."""
    marker = f"cycle_{cycle_id:05d}"
    try:
        with run_io.open_read_stream(outputs_dir, "stage-diagnostics.jsonl", binary=True) as stream:
            return len(_collect_cycle_work_dirs(stream, marker))
    except (OSError, beneath_io.BeneathPathError):
        return 0


def _list_summary(outputs_dir: Path) -> dict[str, Any]:
    """What a list card shows: mode, objective, cycles, best, baseline, v2 metadata, and outcome."""
    from .config import infer_mode

    cfg = _load_yaml(outputs_dir / "config.yaml")
    st = _load_latest_safe(outputs_dir)
    results = _read_json_file(outputs_dir / "results.json")
    results = results if isinstance(results, dict) else {}
    ws = _load_world_state_safe(outputs_dir) if st is None else None
    report = _read_harness_report_safe(outputs_dir)
    v2 = _v2_fields(cfg, results, ws, report)
    v2_metrics = _v2_metric_summary(ws)
    baseline = None
    if st is not None and getattr(st, "baseline_id", None):
        from .trials import Ledger

        b = Ledger(st.trials).get(st.baseline_id)
        baseline = b.pfm if b is not None else None
    elif v2_metrics.get("baseline_pfm") is not None:
        baseline = v2_metrics["baseline_pfm"]
    best_pfm = st.best_metric_values.get("proteoform_pass_count") if st else v2_metrics.get("best_pfm")
    cycles = (
        st.cycle_id
        if st is not None
        else (ws.cycle if ws is not None else int((report or {}).get("cycles_completed") or 0))
    )
    stop_reason = _stop_reason(outputs_dir, results) or (report or {}).get("stop_reason")
    raw_obj = cfg.get("objective") or results.get("objective")
    return {
        "mode": infer_mode(cfg) if cfg else None,
        "objective": (
            _v2_objective(raw_obj, v2.get("program_name"), program_metadata=v2.get("program_metadata"))
            if (cfg or results) else None
        ),
        "cycles": cycles,
        "best_pfm": best_pfm, "baseline_pfm": baseline,
        "decision": (results.get("verification") or {}).get("decision") or results.get("decision"),
        "final_pfm": (results.get("final") or {}).get("pfm"),
        "low_depth_exploratory": (results.get("verification") or {}).get("low_depth_exploratory") is True,
        **({"stop_reason": stop_reason} if stop_reason else {}),
        **v2,
    }


def _trials_view(outputs_dir: Path) -> dict[str, Any]:
    from .trials import Ledger, paired_effects

    st = _load_latest_safe(outputs_dir)
    if st is None or not getattr(st, "trials", None):
        ws = _load_world_state_safe(outputs_dir)
        if ws is None:
            return {"trials": [], "effects": [], "evidence": {}}
        ev = _evidence_view(outputs_dir) or {}
        cfg = _load_yaml(outputs_dir / "config.yaml")
        res = _read_json_file(outputs_dir / "results.json")
        res_d = res if isinstance(res, dict) else {}
        return {
            "harness": "v2",
            "program_name": ws.program_name,
            "program_metadata": _program_metadata_dict(
                ws.program_name,
                custom_phases=cfg.get("phases") or res_d.get("phases"),
                fallback_meta=res_d.get("program_metadata"),
            ),
            "phase": ws.phase,
            "completed_phases": list(ws.completed_phases),
            "elites": ws.elites,
            "evidence_count": len(ws.evidence.all_records()),
            "trials": ws.to_dict()["trials"],
            "effects": [],
            "evidence": {"records": ev.get("evidence", []), "by_kind": ev.get("by_kind", {})},
            "selection_split": "selection",
        }
    ledger = Ledger(st.trials)
    sel = "A" if any(t.split == "A" for t in ledger.all()) else "full"
    try:
        effects = paired_effects(ledger, sel)
    except Exception:  # noqa: BLE001 - a missing result table must not break the panel
        effects = []
    mh = st.metric_history or {}
    evidence = {"shift_evidence": mh.get("_shift_evidence"), "ptm_candidates": mh.get("_shift_ptm_candidates"),
                "mass_error": (st.evidence or {}).get("mass_error")}
    rows = [{k: v for k, v in t.to_dict().items() if k != "result_tsv"} for t in ledger.all()]
    return {"trials": rows, "effects": effects, "evidence": evidence, "selection_split": sel}
