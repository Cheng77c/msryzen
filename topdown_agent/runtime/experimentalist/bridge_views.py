"""Read-side panel views and abort-reason helpers for sweep runs."""
from __future__ import annotations

import json
import logging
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
    """Mode, objective, goal, budget and engine-3 state for the panel's summary row."""
    from .config import infer_mode
    from .objective import parse_objective

    cfg = _load_yaml(outputs_dir / "config.yaml")
    goal = ((cfg.get("goal") or {}).get("threshold")) if isinstance(cfg.get("goal"), dict) else None
    budget = cfg.get("budget") if isinstance(cfg.get("budget"), dict) else {}
    results = _read_json_file(outputs_dir / "results.json")
    results = results if isinstance(results, dict) else {}
    verification = results.get("verification") or (getattr(st, "verification", None) if st else {}) or {}
    raw_obj = cfg.get("objective") or results.get("objective") or verification.get("objective")
    objective = parse_objective(raw_obj) if (cfg or results or verification) else None
    metrics = _overview_trial_metrics(st, verification)
    return {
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
        "baseline_id": getattr(st, "baseline_id", None) if st is not None else None,
        "incumbent_id": getattr(st, "incumbent_id", None) if st is not None else None,
        **metrics,
        "depth_gate_tripped": bool(getattr(st, "depth_gate_tripped", False)) if st else False,
        "stop_reason": _stop_reason(outputs_dir, results),
        "outcome_note": results.get("outcome_note"),
        "failure_reason": verification.get("reason") if verification.get("decision") == "error" else None,
        "stage_diagnostics": _stage_resource_records(outputs_dir),
        "decision": (results.get("verification") or {}).get("decision"),
        "final_pfm": (results.get("final") or {}).get("pfm"),
        **({"low_depth_exploratory": True} if verification.get("low_depth_exploratory") is True else {}),
    }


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
    """What a list card shows: mode, objective, cycles, best, baseline and the outcome."""
    from .config import infer_mode
    from .objective import parse_objective

    cfg = _load_yaml(outputs_dir / "config.yaml")
    st = _load_latest_safe(outputs_dir)
    results = _read_json_file(outputs_dir / "results.json")
    results = results if isinstance(results, dict) else {}
    baseline = None
    if st is not None and getattr(st, "baseline_id", None):
        from .trials import Ledger

        b = Ledger(st.trials).get(st.baseline_id)
        baseline = b.pfm if b is not None else None
    return {
        "mode": infer_mode(cfg) if cfg else None,
        "objective": parse_objective(cfg.get("objective")) if cfg else None,
        "cycles": st.cycle_id if st is not None else 0,
        "best_pfm": st.best_metric_values.get("proteoform_pass_count") if st else None, "baseline_pfm": baseline,
        "decision": (results.get("verification") or {}).get("decision"),
        "final_pfm": (results.get("final") or {}).get("pfm"),
        "low_depth_exploratory": (results.get("verification") or {}).get("low_depth_exploratory") is True,
    }


def _trials_view(outputs_dir: Path) -> dict[str, Any]:
    from .trials import Ledger, paired_effects

    st = _load_latest_safe(outputs_dir)
    if st is None or not getattr(st, "trials", None):
        return {"trials": [], "effects": [], "evidence": {}}
    ledger = Ledger(st.trials)
    sel = "A" if any(t.split == "A" for t in ledger.all()) else "full"
    try:
        effects = paired_effects(ledger, sel)
    except Exception:  # noqa: BLE001 — a missing result table must not break the panel
        effects = []
    mh = st.metric_history or {}
    evidence = {"shift_evidence": mh.get("_shift_evidence"), "ptm_candidates": mh.get("_shift_ptm_candidates"),
                "mass_error": (st.evidence or {}).get("mass_error")}
    rows = [{k: v for k, v in t.to_dict().items() if k != "result_tsv"} for t in ledger.all()]
    return {"trials": rows, "effects": effects, "evidence": evidence, "selection_split": sel}
