"""Formatting and workspace-path sanitization helpers for AutoSearch sweep reports and traces."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from topdown_agent.agent.tools._shared import _make_envelope, model_display_path

_UUID_RE = re.compile(
    r"\b(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{32})\b",
    re.I,
)


def _configs_match(baseline: Any, incumbent: Any) -> bool:
    if not (isinstance(baseline, dict) and isinstance(incumbent, dict)):
        return False
    from topdown_agent.runtime.experimentalist.trials import normalize

    try:
        tools = tuple(sorted(set(baseline) | set(incumbent)))
        return normalize(baseline, tools) == normalize(incumbent, tools)
    except (AttributeError, TypeError, ValueError):
        return False


def _verification_summary(results: dict | None, finalized: bool, state: str | None) -> dict[str, Any]:
    """Describe only the conclusion supported by this run's recorded evidence."""
    if not finalized:
        action = ("等待结果保存；如需更多探索可另起运行。" if state in {"COMPLETED", "ABORTED", "INTERRUPTED"}
                  else "运行未到终态时可请求收尾；暂停时先恢复。")
        return {"status": "pending", "reason": "终态结果尚未就绪", "next_action": action}
    verification = (results or {}).get("verification")
    if not isinstance(verification, dict):
        stop = (results or {}).get("stop_reason") or "未记录"
        return {"status": "unverified", "reason": f"留出验证未完成：没有验证记录；停止原因：{stop}。",
                "next_action": "该运行已结束；如需验证，可另起一次运行。"}
    decision = verification.get("decision")
    reason = str(verification.get("reason") or "未记录原因")
    if decision == "none":
        return {"status": "no_baseline", "reason": f"没有可比较的基线：{reason}",
                "next_action": "检查原因后可另起一次运行。"}
    if decision in {"unverified", "error"}:
        return {"status": "unverified", "reason": f"留出验证未完成：{reason}",
                "next_action": "该运行已结束；检查原因后可另起一次运行。"}
    baseline, incumbent = verification.get("baseline_config"), verification.get("incumbent_config")
    has_configs = isinstance(baseline, dict) and isinstance(incumbent, dict)
    low_depth_exploratory = verification.get("low_depth_exploratory") is True
    if decision == "default" and (_configs_match(baseline, incumbent) or (
            not has_configs and reason == "no configuration beat the baseline during selection")):
        if low_depth_exploratory:
            return {
                "status": "default_no_candidate",
                "low_depth_exploratory": True,
                "reason": ("低深度探索选参（validation=none，p_gain <= 0.50，无留出半区验证）："
                           "没有不同的入选候选，按规则保留默认，无需留出配对。"),
                "next_action": "如需更多探索，可另起一次运行。",
            }
        return {"status": "default_no_candidate", "reason": "没有不同的入选候选，按规则保留默认，无需留出配对。",
                "next_action": "如需更多探索，可另起一次运行。"}
    if verification.get("validation") == "none" and low_depth_exploratory and decision == "tuned":
        return {
            "status": "exploratory_unverified",
            "low_depth_exploratory": True,
            "reason": f"低深度探索选参（validation=none，p_gain <= 0.50，未经留出半区验证）：{reason}",
            "next_action": ("当前增益属全谱探索结果（存在过拟合噪声风险）；"
                            "若有平行重复进样，建议在未参与调参的重复针上独立验证该配置。"),
        }
    pair = verification.get("heldout_paired")

    def recorded_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    if (decision in {"default", "tuned"} and recorded_number(verification.get("baseline_heldout"))
            and recorded_number(verification.get("incumbent_heldout")) and isinstance(pair, dict)
            and all(recorded_number(pair.get(k)) for k in ("gained", "lost", "delta", "p_gain"))):
        return {"status": "paired", "reason": f"留出配对完成，决策为 {decision}：{reason}",
                "next_action": "可查看配对结果与采纳配置。"}
    return {"status": "unverified", "reason": f"留出验证未完成或没有可比配对：{reason}",
            "next_action": "该运行已结束；如需验证，可另起一次运行。"}


def _finite_number(value: Any) -> int | float | None:
    return (
        value
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        else None
    )


def _normalize_decision(raw: Any, reason: str, caveats: list[str]) -> str:
    if raw in {"tuned", "default"}:
        return str(raw)
    prefix = {"none": "no baseline", "error": "verification error", "unverified": "unverified"}.get(
        raw, f"unrecognized decision {raw!r}",
    )
    caveats.append(f"{prefix}: {reason}" if reason else prefix)
    return "none" if raw == "none" else "unverified"


def _resolve_final_full_pfm(
    results: dict[str, Any], ver: dict[str, Any], decision: str, caveats: list[str],
) -> tuple[int | float | None, str | None]:
    if decision not in {"tuned", "default"}:
        return None, None
    fb = results.get("final") if isinstance(results.get("final"), dict) else None
    split = fb.get("split") if fb else None
    if ver.get("final_skipped"):
        caveats.append(f"final full-data run skipped: {ver['final_skipped']}")
        return None, split
    if fb and fb.get("status") != "ok":
        caveats.append(f"final full-data run status is {fb.get('status')!r}")
        return None, split
    pfm = _finite_number(fb.get("pfm")) if fb else None
    return (pfm if pfm is not None else _finite_number(ver.get("final_full_pfm"))), split


def _append_factual_caveats(ver: dict[str, Any], fb: Any, uncertain: bool, caveats: list[str]) -> None:
    low = ver.get("validation") == "none" and ver.get("low_depth_exploratory") is True
    rp = _finite_number(ver.get("replace_p")) if low else None
    p_txt = (f"{rp:.2f}" if round(rp, 2) == rp else f"{rp:g}") if rp is not None else ""
    low_msg = (f"low_depth_exploratory: selected with p_gain <= {p_txt} without held-out split" if p_txt
               else "low_depth_exploratory: exploratory selection without held-out split")
    caveats.extend(msg for cond, msg in (
        (ver.get("validation") == "none", "validation=none: no held-out verification split"),
        (low, low_msg),
        (ver.get("suspect") is True, "held-out candidate gain flagged with isotope-error rise; defaults kept"),
        (uncertain, "comparability_uncertain: effective FDR anomaly flagged during run"),
    ) if cond)
    diag = fb.get("diagnostics") if isinstance(fb, dict) else None
    pfm_std = _finite_number(diag.get("pfm_std")) if isinstance(diag, dict) else None
    if pfm_std is not None and pfm_std > 0:
        caveats.append(f"pfm_std={pfm_std} (subsample noise band)")


def _report_summary(results: dict | None, finalized: bool, status: dict[str, Any]) -> dict[str, Any]:
    """Build factual report summary separating full-data outcomes from held-out checks."""
    ver = results.get("verification") if finalized and isinstance(results, dict) else None
    if not finalized or not isinstance(ver, dict):
        stop = results.get("stop_reason") if finalized and isinstance(results, dict) else None
        msg = ("terminal results are not finalized yet" if not finalized
               else f"no verification record (stop_reason={stop})" if stop else "no verification record")
        return {
            "decision": None if not finalized else "unverified",
            "final_full_pfm": None,
            "comparable_to_full": False,
            "heldout": {"baseline": None, "incumbent": None, "paired": None, "resolvable": None},
            "caveats": [msg],
        }
    caveats: list[str] = []
    decision = _normalize_decision(ver.get("decision"), str(ver.get("reason") or ""), caveats)
    paired, resolvable = ver.get("heldout_paired"), ver.get("heldout_resolvable")
    heldout = {"baseline": _finite_number(ver.get("baseline_heldout")),
               "incumbent": _finite_number(ver.get("incumbent_heldout")),
               "paired": dict(paired) if isinstance(paired, dict) else None,
               "resolvable": resolvable if isinstance(resolvable, bool) else None}
    pfm, split = _resolve_final_full_pfm(results or {}, ver, decision, caveats)
    uncertain = bool(status.get("comparability_uncertain"))
    _append_factual_caveats(ver, (results or {}).get("final"), uncertain, caveats)
    comparable = decision in {"tuned", "default"} and pfm is not None and not uncertain and split in {None, "full"}
    return {"decision": decision, "final_full_pfm": pfm, "heldout": heldout,
            "comparable_to_full": comparable, "caveats": caveats}


def _concise_report(
    run_id: str, status: dict[str, Any], results: dict | None,
    finalized: bool, summary: dict[str, Any],
) -> dict[str, Any]:
    """Return compact state, best result values, and verification summary for concise reports."""
    res = results if isinstance(results, dict) else {}
    ver = res.get("verification") if isinstance(res.get("verification"), dict) else {}
    fin = res.get("final") if isinstance(res.get("final"), dict) else {}
    out: dict[str, Any] = {
        "run_id": run_id,
        "state": status.get("state"),
        "finished_at": status.get("finished_at"),
        "finalized": finalized,
        "stop_reason": res.get("stop_reason") or status.get("stop_reason"),
        "results": results,
        "verification_summary": summary,
        "summary": _report_summary(results, finalized, status),
    }
    if status.get("failure_reason"):
        out["failure_reason"] = status["failure_reason"]
    if (decision := ver.get("decision") or res.get("decision")) is not None:
        out["decision"] = decision
    if (obj := res.get("objective") or ver.get("objective") or status.get("objective")) is not None:
        out["objective"] = obj
    if ver.get("adopted_by") is not None:
        out["adopted_by"] = ver["adopted_by"]
    if (pfm := fin.get("pfm") if fin.get("pfm") is not None else ver.get("final_full_pfm")) is not None:
        out["final_full_pfm"] = pfm
    if res.get("best_metric_values") is not None:
        out["best_metric_values"] = res["best_metric_values"]
    if (best := res.get("best_params") or res.get("best_config")) is not None:
        out["best_params"] = best
    return out


def _sanitize_str(text: str, ws_root: str | Path | None, *, strip_uuid: bool) -> str:
    if "\n" not in text and " " not in text and text.startswith("/"):
        text = model_display_path(text, ws_root) or text
    roots = {str(Path(str(ws_root))).rstrip("/"), str(Path(str(ws_root)).resolve()).rstrip("/")} if ws_root else ()
    for clean in sorted((r for r in roots if r), key=len, reverse=True):
        text = re.sub(re.escape(clean) + r"(?=$|['\",;:)\]\s])", ".", text.replace(clean + "/", ""))
    return _UUID_RE.sub("<id>", text) if strip_uuid else text


def _relativize_value(val: Any, ws_root: str | Path | None, *, strip_uuid: bool = False) -> Any:
    """Recursively replace workspace root paths (and optionally UUIDs) in nested values."""
    if isinstance(val, str):
        return _sanitize_str(val, ws_root, strip_uuid=strip_uuid)
    if isinstance(val, dict):
        return {k: _relativize_value(v, ws_root, strip_uuid=strip_uuid) for k, v in val.items()}
    return [_relativize_value(v, ws_root, strip_uuid=strip_uuid) for v in val] if isinstance(val, list) else val


async def _detailed_report_payload(
    sm: Any, run_id: str, run_state: tuple[dict[str, Any], Any, bool],
    verification_summary: dict[str, Any], ws_root: str | Path | None,
) -> dict[str, Any]:
    """Assemble and relativize the detailed AutoSearch report envelope payload."""
    from topdown_agent.runtime.experimentalist.notifications import (
        autosearch_comparison_paths,
        autosearch_comparison_sentence,
        drop_missing_trial_paths,
    )

    status, results, finalized = run_state
    candidates = await sm.get_candidate_modifications(run_id)
    hyps = await sm.list_hypotheses(run_id)
    hyp_summary = [{
        "hypothesis_id": h.get("hypothesis_id"), "knob": h.get("knob"),
        "expected_direction": h.get("expected_direction"),
        "latest_verdict": h["verdicts"][-1].get("verdict") if h.get("verdicts") else None,
    } for h in hyps]
    report_data = {
        "run_id": run_id, "outputs_dir": status.get("outputs_dir"), "state": status.get("state"),
        "finished_at": status.get("finished_at"), "stop_reason": status.get("stop_reason"),
        "failure_reason": status.get("failure_reason"), "stage_diagnostics": status.get("stage_diagnostics"),
        "finalized": finalized, "results": results, "verification_summary": verification_summary,
        "summary": _report_summary(results, finalized, status),
        "candidate_modifications": candidates, "hypotheses_summary": hyp_summary, "hypotheses_count": len(hyps),
    }
    drop_missing_trial_paths(report_data)
    comparison_paths = autosearch_comparison_paths(report_data)
    if comparison_paths is not None:
        report_data["comparison_paths"] = comparison_paths
    clean_data = _relativize_value(report_data, ws_root, strip_uuid=True)
    fact_sentence = autosearch_comparison_sentence(clean_data.get("comparison_paths")) if finalized else ""
    reason = _relativize_value(verification_summary["reason"], ws_root, strip_uuid=True)
    message = (
        "终态结果已就绪；" + reason
        + (f" {fact_sentence}" if fact_sentence else "")
        if finalized
        else "终态结果尚未就绪；假设/候选可能也不全"
    )
    return _make_envelope(
        ok=True, kind="autosearch_report", data=clean_data,
        message=message, allowed_actions=["inspect_autosearch", "control_autosearch", "manage_autosearch"],
    )


def _concise_trace(kind: str, data: dict[str, Any]) -> dict[str, Any]:
    """Trim verbose trace fields for response_format='concise'."""
    if kind == "cycles":
        return {"cycles": [
            {k: c[k] for k in ("cycle_id", "status", "best_metric_value") if k in c}
            for c in data["cycles"]
        ]}
    if kind == "cycle":
        return {"cycle_id": data["cycle_id"], "stages": [
            {k: s[k] for k in ("stage_name", "stage_order", "summary", "fallback_used") if k in s}
            for s in data["stages"]
        ]}
    if kind == "hypothesis":
        h = data["hypothesis"]
        verdicts = h.get("verdicts") or []
        return {"hypothesis": {
            "hypothesis_id": h.get("hypothesis_id"),
            "knob": h.get("knob"),
            "expected_direction": h.get("expected_direction"),
            "latest_verdict": verdicts[-1].get("verdict") if verdicts else None,
        }}
    return data
