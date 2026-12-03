"""Estimate what the baseline plus one search round cost, from earlier runs of the same inputs.

Basis: the run folders under the given root. A run counts when its config names the same input
(mzML or msalign) and the same FASTA, and its checkpoint holds a baseline trial that actually ran
(none of its stages reused a cached artifact). Baseline hours are the tool seconds the trial
recorded; the round is the mean of the wall hours of the cycles the run completed. A run that
completed no cycle contributes its baseline only. With several matching runs the smallest estimate
is used, so a warm or lucky record never makes the check stricter than the records support.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io

from .checkpoint import CheckpointManager
from .config import infer_mode


def _key(path: str | None) -> str:
    return str(Path(path).resolve()) if path else ""


def suggested_min_hours(est: dict[str, Any], validation: str | None) -> float:
    """The estimate plus the verification the controller holds back (4 baseline searches under
    holdout, see controller.verification_estimate_hours), rounded up to half an hour."""
    import math
    extra = 0.0 if validation == "none" else 4 * est["baseline_hours"]
    return math.ceil((est["hours"] + extra) * 2) / 2


def _iter_run_dirs(root: Path) -> list[Path] | None:
    try:
        entries = beneath_io.listdir(root)
    except (OSError, beneath_io.BeneathPathError):
        return None
    return sorted(
        root / e.name for e in entries
        if not e.is_symlink() and e.is_dir(follow_symlinks=False)
    )


def estimate_first_round(
    outputs_root: Path | str, *, mzml_path: str | None = None, dataset_path: str | None = None,
    fasta_path: str | None = None, mode: str | None = None,
) -> dict[str, Any] | None:
    """{"hours", "baseline_hours", "round_hours", "run_ids"} or None when no run supports one."""
    import yaml

    root = Path(outputs_root)
    want = {"mode": mode or infer_mode({"mzml_path": mzml_path, "dataset_path": dataset_path}),
            "mzml": _key(mzml_path), "dataset": _key(dataset_path), "fasta": _key(fasta_path)}
    dirs = _iter_run_dirs(root)
    if dirs is None:
        return None
    best: dict[str, Any] | None = None
    for d in dirs:
        try:
            cfg = yaml.safe_load(run_io.read_text_beneath(d, "config.yaml"))
        except (OSError, ValueError, yaml.YAMLError, beneath_io.BeneathPathError):
            continue
        if not isinstance(cfg, dict):
            continue
        have = {"mode": cfg.get("mode") or infer_mode(cfg), "mzml": _key(cfg.get("mzml_path")),
                "dataset": _key(cfg.get("dataset_path")), "fasta": _key(cfg.get("fasta_path"))}
        if have != want:
            continue
        try:
            state = CheckpointManager(d).load_latest()
        except Exception:  # noqa: BLE001 — an unreadable record is simply not evidence
            continue
        if state is None:
            continue
        base = next((t for t in state.trials if t.get("role") == "baseline" and t.get("status", "ok") == "ok"), None)
        if base is None or any((base.get("cached") or {}).values()):
            continue
        baseline_h = sum((base.get("cost_seconds") or {}).values()) / 3600.0
        if baseline_h <= 0:
            continue
        cycles = [h for h in state.cycle_wall_hours if h > 0]
        round_h = sum(cycles) / len(cycles) if cycles else None
        hours = baseline_h + (round_h or 0.0)
        if best is None or hours < best["hours"]:
            best = {"hours": hours, "baseline_hours": baseline_h, "round_hours": round_h, "run_ids": [d.name]}
    return best
