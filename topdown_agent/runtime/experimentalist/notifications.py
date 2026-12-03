"""NotificationDispatcher — file-only (Slack deferred).

See design §F5 + requirements Q2.

File: outputs/<run-id>/notifications.jsonl (append-only)
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

NotificationLevel = Literal[
    "info", "approval_required", "fallback_taken",
    "run_paused", "run_completed",
]


@dataclass(frozen=True, slots=True)
class Notification:
    notification_id: str
    run_id: str
    timestamp: str               # ISO8601
    level: NotificationLevel
    proposal_id: str | None
    message: str
    awaiting_user: bool = False
    timeout_at: str | None = None


def make_notification(
    run_id: str,
    level: NotificationLevel,
    message: str,
    proposal_id: str | None = None,
    awaiting_user: bool = False,
    timeout_at: str | None = None,
) -> Notification:
    return Notification(
        notification_id="n-" + uuid.uuid4().hex[:10],
        run_id=run_id,
        timestamp=_utcnow(),
        level=level,
        proposal_id=proposal_id,
        message=message,
        awaiting_user=awaiting_user,
        timeout_at=timeout_at,
    )


class NotificationDispatcher:
    """Append-only file dispatcher. Slack webhook is a no-op TODO."""

    def __init__(self, output_dir: Path, slack_webhook: str | None = None) -> None:
        self._dir = output_dir
        self._path = output_dir / "notifications.jsonl"
        self._slack = slack_webhook  # TODO: implement in P3-extension

    def dispatch(self, n: Notification) -> Path:
        self._dir.mkdir(parents=True, exist_ok=True)
        with open(self._path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(n), sort_keys=True) + "\n")
        return self._path

    def read_since(self, since_iso: str | None = None) -> list[Notification]:
        if not self._path.exists():
            return []
        out: list[Notification] = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if since_iso is not None and d["timestamp"] < since_iso:
                continue
            out.append(Notification(**d))
        return out


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _existing_abs_dir(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        path = Path(value)
        if not path.is_absolute():
            return None
        return str(path) if path.is_dir() else None
    except OSError:
        return None


def _existing_abs_file(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        path = Path(value)
        if not path.is_absolute():
            return None
        return str(path) if path.is_file() else None
    except OSError:
        return None


_REASON_UNRECORDED = "未采纳，原因未记录 (not adopted, reason not recorded)"


def _trial_view(raw: Any) -> dict | None:
    """A recorded trial as the notice shows it; the result path only if the file still exists."""
    if not isinstance(raw, dict):
        return None
    tsv = _existing_abs_file(raw.get("result_tsv"))
    view = {k: raw.get(k) for k in ("trial_id", "role", "split", "score", "config")}
    view["result_tsv"] = tsv
    view["result_file_available"] = tsv is not None
    return view


def drop_missing_trial_paths(data: dict) -> None:
    """Blank the recorded result path of the baseline / best trial when its file is gone."""
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, dict):
        return
    for key in ("baseline_trial", "best_scoring_trial"):
        rec = results.get(key)
        if isinstance(rec, dict) and rec.get("result_tsv") and not _existing_abs_file(rec["result_tsv"]):
            results[key] = {**rec, "result_tsv": None}


def autosearch_comparison_paths(data: dict) -> dict | None:
    """Return explicit outputs_dir, adopted/default full result tables, and held-out table scope."""
    if not isinstance(data, dict):
        return None
    results = data.get("results") if isinstance(data.get("results"), dict) else None
    if not results:
        return None
    verification = results.get("verification") if isinstance(results.get("verification"), dict) else {}
    final = results.get("final") if isinstance(results.get("final"), dict) else {}

    outputs_dir = _existing_abs_dir(data.get("outputs_dir"))

    decision = (
        verification.get("decision")
        or final.get("decision")
        or data.get("decision")
        or results.get("decision")
    )
    decision_str = str(decision) if decision else None

    adopted_cfg = results.get("adopted_config")
    if not isinstance(adopted_cfg, dict):
        adopted_cfg = verification.get("adopted_config")
    has_tuned = bool(
        isinstance(adopted_cfg, dict)
        and any(isinstance(v, dict) and v for v in adopted_cfg.values())
    )
    if decision_str == "default" or (decision_str is not None and not has_tuned):
        adopted_summary: Any = "default"
    elif has_tuned and isinstance(adopted_cfg, dict):
        adopted_summary = {k: v for k, v in adopted_cfg.items() if isinstance(v, dict) and v}
    else:
        adopted_summary = None

    final_tsv_str = _existing_abs_file(final.get("result_tsv")) or _existing_abs_file(
        verification.get("final_full_result_tsv")
    )
    default_tsv_str = _existing_abs_file(verification.get("default_full_result_tsv"))

    same_file = bool(
        final_tsv_str
        and default_tsv_str
        and os.path.normpath(final_tsv_str) == os.path.normpath(default_tsv_str)
    )

    bh_str = _existing_abs_file(verification.get("baseline_heldout_result_tsv"))
    ih_str = _existing_abs_file(verification.get("incumbent_heldout_result_tsv"))

    out: dict[str, Any] = {
        "outputs_dir": outputs_dir,
        "decision": decision_str,
        "adopted_config": adopted_summary,
        "final_full_result_tsv": final_tsv_str,
        "default_full_result_tsv": default_tsv_str,
        "same_config_same_full_file": same_file,
    }
    if bh_str or ih_str:
        out["heldout_result_tables"] = {
            "scope": "heldout_split_only",
            "baseline": bh_str,
            "incumbent": ih_str,
        }
    # Additive: the baseline trial and the highest-scoring selection trial, apart from
    # the adopted configuration (they differ when the best trial was not adopted).
    if (baseline_view := _trial_view(results.get("baseline_trial"))) is not None:
        out["baseline_trial"] = baseline_view
    raw_best = results.get("best_scoring_trial")
    if (best_view := _trial_view(raw_best)) is not None:
        best_view["adopted"] = bool(raw_best.get("adopted"))
        if not best_view["adopted"]:
            best_view["not_adopted_reason"] = raw_best.get("not_adopted_reason") or _REASON_UNRECORDED
        out["best_scoring_trial"] = best_view
    return out


def autosearch_comparison_sentence(paths: dict | None) -> str:
    """One factual sentence naming outputs_dir, adopted/default tables, same-file fact, and held-out scope."""
    if not isinstance(paths, dict):
        return ""
    outputs_dir = paths.get("outputs_dir")
    final_tsv = paths.get("final_full_result_tsv")
    default_tsv = paths.get("default_full_result_tsv")
    heldout = paths.get("heldout_result_tables")
    if not any((outputs_dir, final_tsv, default_tsv, heldout, paths.get("best_scoring_trial"))):
        return ""

    parts: list[str] = []
    if outputs_dir:
        parts.append(f"Outputs dir: {outputs_dir}.")

    adopted = paths.get("adopted_config")
    if adopted == "default" or paths.get("decision") == "default":
        cfg_desc = "default"
    elif isinstance(adopted, dict) and adopted:
        cfg_desc = f"tuned {json.dumps(adopted, separators=(',', ':'), sort_keys=True)}"
    else:
        cfg_desc = str(paths.get("decision") or "unknown")

    if final_tsv or default_tsv or paths.get("decision"):
        if paths.get("same_config_same_full_file"):
            parts.append(
                f"Adopted config: {cfg_desc} (final full result table: {final_tsv}; "
                f"default full result table: {default_tsv}; same config and same file)."
            )
        else:
            if default_tsv:
                default_desc = str(default_tsv)
            elif heldout:
                default_desc = "none (default evaluated on held-out split only)"
            else:
                default_desc = "none"
            parts.append(
                f"Adopted config: {cfg_desc} (final full result table: {final_tsv or 'none'}; "
                f"default full result table: {default_desc})."
            )

    if isinstance(heldout, dict):
        parts.append(
            "Held-out stage result tables (held-out split only, not full-dataset totals): "
            f"baseline={heldout.get('baseline') or 'none'}, "
            f"incumbent={heldout.get('incumbent') or 'none'}."
        )
    best = paths.get("best_scoring_trial")
    if isinstance(best, dict) and not best.get("adopted"):
        cfg = best.get("config")
        cfg_text = cfg if isinstance(cfg, str) else json.dumps(cfg, separators=(",", ":"), sort_keys=True)
        table = (str(best["result_tsv"]) if best.get("result_tsv")
                 else "result file unavailable (结果文件不可用)")
        parts.append(
            f"Highest-scoring explored trial {best.get('trial_id')} (config: {cfg_text}; "
            f"score {best.get('score')}; result table: {table}) is NOT the adopted config; "
            f"{('reason: ' + best['not_adopted_reason']) if best.get('not_adopted_reason') and best['not_adopted_reason'] != _REASON_UNRECORDED else _REASON_UNRECORDED}."
        )
    base = paths.get("baseline_trial")
    if isinstance(base, dict) and isinstance(best, dict) and not best.get("adopted"):
        parts.append(
            f"Baseline trial {base.get('trial_id')} (score {base.get('score')}; result table: "
            f"{base.get('result_tsv') or 'result file unavailable (结果文件不可用)'})."
        )
    return " ".join(parts)
