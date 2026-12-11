"""Formatting and workspace-path sanitization helpers for AutoSearch sweep reports and traces."""
from __future__ import annotations

import math
import os
import re
import stat
from pathlib import Path
from typing import Any

from topdown_agent.agent.tools._shared import _make_envelope, model_display_path, tool_error
from topdown_agent.path_bounds import is_within, is_within_nofollow
from topdown_agent.service import beneath_io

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


def _attach_v2_report_fields(
    out: dict[str, Any],
    status: dict[str, Any],
    res: dict[str, Any],
    ev_fallback: dict[str, Any] | None = None,
) -> None:
    if (harness := res.get("harness") or status.get("harness")) is not None:
        out["harness"] = harness
    if (prog := res.get("program_name") or status.get("program_name")) is not None:
        out["program_name"] = prog
    if (elites := res.get("elites") if isinstance(res.get("elites"), dict) else status.get("elites")) is not None:
        out["elites"] = elites
    if (phase := res.get("phase") or status.get("phase")) is not None:
        out["phase"] = phase
    if (completed := res.get("completed_phases") or status.get("completed_phases")) is not None:
        out["completed_phases"] = completed
    ev_summary = res.get("evidence_summary")
    if not isinstance(ev_summary, dict) and isinstance(ev_fallback, dict):
        ev_summary = {
            "total": ev_fallback.get("total_count", ev_fallback.get("count", 0)),
            "by_kind": ev_fallback.get("by_kind", {}),
            "top": (ev_fallback.get("evidence") or [])[:10],
        }
    if isinstance(ev_summary, dict):
        out["evidence_summary"] = ev_summary


def _concise_report(
    run_id: str, status: dict[str, Any], results: dict | None,
    finalized: bool, summary: dict[str, Any],
) -> dict[str, Any]:
    """Return compact state, best result values, v2 elites/evidence, and verification summary."""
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
    _attach_v2_report_fields(out, status, res)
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
    res_dict = results if isinstance(results, dict) else {}
    is_v2 = res_dict.get("harness") == "v2" or status.get("harness") == "v2"
    ev_fallback = await sm.get_evidence(run_id) if is_v2 else None
    _attach_v2_report_fields(report_data, status, res_dict, ev_fallback=ev_fallback)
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
    if kind == "evidence":
        return {
            "program_name": data.get("program_name"),
            "kind_filter": data.get("kind_filter"),
            "count": data.get("count", 0),
            "total_count": data.get("total_count", 0),
            "by_kind": data.get("by_kind", {}),
            "evidence": (data.get("evidence") or [])[:20],
        }
    if kind == "world_state":
        ws = data.get("world_state") or {}
        return {"world_state": {
            "run_id": ws.get("run_id"),
            "program_name": ws.get("program_name"),
            "phase": ws.get("phase"),
            "cycle": ws.get("cycle"),
            "completed_phases": ws.get("completed_phases") or [],
            "baseline_id": ws.get("baseline_id"),
            "incumbent_id": ws.get("incumbent_id"),
            "elites": (ws.get("archive") or {}).get("elites") or {},
            "evidence_count": ws.get("evidence_count", len(ws.get("evidence") or ())),
            "trial_count": len(ws.get("trials") or ()),
        }}
    return data


async def _fetch_trace_payload(
    sm: Any, run_id: str, kind: str, ref: str | None, response_format: str, next_run_id: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch trace payload for inspect_autosearch(view='trace') with fail-closed validation."""
    if kind == "cycles":
        return {"cycles": await sm.list_cycles(run_id)}, None
    if kind == "cycle":
        if ref is None or not str(ref).isdigit():
            return None, tool_error(
                "INVALID_ARGUMENT", "kind='cycle' needs ref set to a cycle_id (an integer).",
                "Take a cycle_id from kind='cycles' and pass it as ref.", field="ref",
            )
        cid = int(ref)
        return {"cycle_id": cid, "stages": await sm.list_cycle_stages(run_id, cid)}, None
    if kind == "hypothesis":
        if ref is None:
            return None, tool_error(
                "INVALID_ARGUMENT", "kind='hypothesis' needs ref set to a hypothesis_id.",
                "Take a hypothesis_id from view='report' and pass it as ref.", field="ref",
            )
        detail = await sm.get_hypothesis_detail(run_id, str(ref))
        if detail is None:
            return None, tool_error(
                "NOT_FOUND", f"hypothesis not found: {ref}",
                "Take a hypothesis_id from view='report' and pass it as ref.", field="ref",
            )
        return {"hypothesis": detail}, None
    if kind == "evidence":
        ev = await sm.get_evidence(run_id, kind=ref or None)
        return (ev, None) if ev is not None else (
            None, tool_error("NOT_FOUND", f"AutoSearch run not found: {run_id}", next_run_id, field="run_id"),
        )
    if kind == "world_state":
        ws = await sm.get_world_state(run_id)
        return ({"world_state": ws}, None) if ws is not None else (
            None, tool_error("NOT_FOUND", f"WorldState not found: {run_id}", next_run_id, field="run_id"),
        )
    return {"log_tail": await sm.read_log_tail(run_id, 15 if response_format == "concise" else 50)}, None


def _resolve_confined_variant_table(raw_path: str, ws_root: Path) -> str:
    """Resolve and validate *raw_path* strictly inside *ws_root* without registering external roots."""
    raw_s = raw_path.strip()
    if not raw_s or "\x00" in raw_s or ".." in Path(raw_s).parts:
        raise ValueError(f"variant_table_path escapes workspace: {raw_path!r}")
    cand = Path(raw_s) if os.path.isabs(raw_s) else (ws_root / raw_s)
    if not is_within_nofollow(ws_root, cand) or not is_within(ws_root, cand):
        raise ValueError(f"variant_table_path must reside inside the workspace: {raw_path!r}")
    rel = beneath_io.rel_from_path(ws_root, cand)
    try:
        st = beneath_io.call_with_anchor(ws_root, beneath_io.stat_entry, ws_root, rel, follow=False)
    except (FileNotFoundError, OSError, beneath_io.BeneathPathError) as exc:
        raise ValueError(f"variant_table_path is unreadable or escapes workspace: {raw_path!r}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"variant_table_path must be a regular file inside the workspace: {raw_path!r}")
    return str(ws_root / rel)


def _validate_v2_tool_args(
    v2_args: dict[str, Any],
    fixed_params: dict[str, dict[str, Any]] | None,
    inputs: dict[str, Any],
    ctx: Any,
) -> None:
    """Fail-closed validation for v2 program/pipeline/template/phases and confined pipeline paths."""
    if all(v2_args.get(k) is None for k in ("program_name", "pipeline", "template", "phases")):
        return
    from topdown_agent.runtime.experimentalist.config import (
        bind_fact_registered_roots,
        input_read_scope,
        validate_input_read_path,
    )
    from topdown_agent.runtime.search_harness.custom_phases import resolve_v2_scenario_fields
    from topdown_agent.runtime.search_harness.pipeline_builder import validate_v2_pipeline_and_fixed
    from topdown_agent.service import toolsandbox_host

    payload = {k: v for k, v in v2_args.items() if v is not None}
    _prog, _har, _obj, pipe_doc, tpl_name, _ph = resolve_v2_scenario_fields(payload)
    raw_inputs = tuple(str(inputs[k]) for k in ("mzml_path", "dataset_path", "fasta_path") if inputs.get(k))
    reg_roots = tuple(ctx.roots.values()) if getattr(ctx, "roots", None) else ()
    allowed_roots = (ctx.root, *(Path(r) for r in reg_roots))

    def _confined_path(raw_path: Path | str, *, field: str = "input") -> Path:
        checked = validate_input_read_path(raw_path, field=field)
        raw_s = os.fspath(checked)
        if not any(is_within_nofollow(root, raw_s) and is_within(root, raw_s) for root in allowed_roots):
            raise ValueError(f"{field} refused: path escapes workspace ({raw_s})")
        return checked

    with (
        toolsandbox_host.host_read_scope(workspace_root=ctx.root),
        bind_fact_registered_roots(reg_roots or None),
        input_read_scope(ctx.root, registered_roots=reg_roots or None),
    ):
        validate_v2_pipeline_and_fixed(
            pipe_doc, fixed_params or {}, raw_inputs, _confined_path, template_name=tpl_name,
        )
