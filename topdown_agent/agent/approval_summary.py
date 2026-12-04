"""Human-readable fallback summaries for approval payloads."""
from __future__ import annotations

from typing import Any

_MAX_OPS_IN_SUMMARY = 4


def _format_edit_op(op: dict[str, Any]) -> str:
    """Describe one applied edit_workflow operation concisely."""
    name = str(op.get("op") or "edit")
    if name in {"connect", "disconnect"} and op.get("from") and op.get("to"):
        return f"{name}({op['from']}->{op['to']})"
    target = (
        op.get("step_id")
        or op.get("template_id")
        or op.get("manifest_id")
        or op.get("name")
        or op.get("source_tab_id")
    )
    return f"{name}({target})" if target else name


def summarize_workflow_edit(plan: dict[str, Any]) -> str:
    """Build a non-empty summary for an edit_workflow approval card."""
    target = "new tab" if plan.get("opened") else str(plan.get("tab_id") or "workflow")
    applied = [item for item in (plan.get("applied") or []) if isinstance(item, dict)]
    ops_parts = [_format_edit_op(item) for item in applied[:_MAX_OPS_IN_SUMMARY]]
    if len(applied) > _MAX_OPS_IN_SUMMARY:
        ops_parts.append(f"+{len(applied) - _MAX_OPS_IN_SUMMARY} more")
    before_steps = len((plan.get("before") or {}).get("steps") or [])
    after_steps = len((plan.get("after") or {}).get("steps") or [])
    ops_text = ", ".join(ops_parts)
    if ops_text:
        return f"Edit workflow ({target}): {ops_text} ({before_steps} -> {after_steps} steps)"
    return f"Edit workflow ({target}): {before_steps} -> {after_steps} steps"


def summarize_cancel_target(target: Any, target_id: Any) -> str:
    """Build a non-empty summary for a cancel_workflow approval card."""
    tid = str(target_id).strip() if target_id else ""
    if target == "node" and tid:
        return f"Cancel workflow step {tid}"
    if tid:
        return f"Cancel workflow run {tid}"
    return "Cancel workflow run"


def summarize_runner(action: str, steps: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    """Build a non-empty summary for a runner approval card."""
    plans = meta.get("plans")
    if isinstance(plans, list) and len(plans) > 1:
        return f"Run {len(plans)} workflows ({len(steps)} steps)"
    if steps:
        unit = "step" if len(steps) == 1 else "steps"
        return f"Run workflow ({len(steps)} {unit})"
    return f"Run {action or 'workflow'}"


def nonempty_rationale(tc_name: str, reason: str, code: str | None) -> str:
    """Ensure a generic permission approval always carries a non-empty rationale."""
    cleaned = str(reason or "").strip()
    if cleaned:
        return reason
    if code:
        return f"{tc_name}: {code}"
    return f"{tc_name} requires approval"
