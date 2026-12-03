"""P3-A4: when a run with a sample manifest stops on a partial failure, and what the second pass is.

Pure: no I/O. The runner (``dag_runner``) gives the facts as structured fields on its
``WorkflowRef`` — nothing here reads a step label to find out what failed — and the adapter
turns the offer into the run's state (``run_table.enter_decision``)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: statuses of a step that counts as failed (the same words ``tab_summary`` uses)
FAILED_STATES = frozenset({"FAILED", "SUBMIT_FAILED"})
RETRY = "retry_failed"
EXCLUDE = "exclude_and_continue"
ACCEPT = "accept_and_continue"
ACTIONS = (RETRY, EXCLUDE, ACCEPT)

DECISION_INVALID = "DECISION_INVALID"
DECISION_ALREADY_TAKEN = "DECISION_ALREADY_TAKEN"
DECISION_NOT_PENDING = "DECISION_NOT_PENDING"
DECISION_INCOMPLETE = "DECISION_INCOMPLETE"
DECISION_EMPTY = "DECISION_EMPTY"


@dataclass
class ResumeSeed:
    """What the second pass of one run starts from (design 5.5): the run's own finished nodes.

    ``seeds``: ``step_id -> {"done": bool, "node_id", "output_files", "shards": {key: {"node_id",
    "output_files", "sample_key"}}}``. ``done``: the step is complete as it stands and is not run
    again; otherwise only the shards listed are taken over and every other shard runs.
    ``excluded``: sample keys left out of the pass altogether; ``excluded_labels``: the labels of
    the failed entries that stay in run.json marked ``excluded``."""
    seeds: dict[str, dict[str, Any]] = field(default_factory=dict)
    excluded: tuple[str, ...] = ()
    excluded_labels: tuple[str, ...] = ()
    prior_manifest: dict[str, Any] | None = None
    pass_no: int = 2
    action: str = RETRY
    head_node_id: str | None = None


def needs_decision(
    *, statuses: list[str], shard_failures: list[dict[str, Any]], other_failures: list[str],
    sharded_ok: dict[str, int], skipped_steps: list[str],
) -> dict[str, Any] | None:
    """The offer of a run that stopped on sample failures, or None when the run just ends.

    * a cancelled step: the run is CANCELLED, whatever else failed (cancel comes first);
    * a failure that is not on a sample's shard (an unsharded step, a check of the whole run):
      excluding samples would not help, FAILED as before;
    * no failed shard: nothing to decide;
    * a sharded step on which every shard failed: nothing is left to keep, FAILED;
    * otherwise: NEEDS_DECISION. ``exclude_and_continue`` is offered only when every failure
      names its sample (P15: the exclusion must contain all failed samples)."""
    if any(s == "CANCELLED" for s in statuses):
        return None
    if other_failures or not shard_failures:
        return None
    if any(sharded_ok.get(f["step_id"], 0) == 0 for f in shard_failures):
        return None
    options = [RETRY]
    if all(f.get("sample_key") for f in shard_failures):
        options.append(EXCLUDE)
    return {"failed": shard_failures, "skipped_steps": sorted(set(skipped_steps)), "options": options}


def offer_for_ref(ref: Any, *, has_samples: bool = False) -> dict[str, Any] | None:
    """Build a structured decision offer from a finished ``WorkflowRef``, or ``None``."""
    vfail = list(getattr(ref, "verify_failures", ()) or ())
    if vfail:
        return _verify_offer(ref, vfail)
    if not has_samples:
        return None
    return needs_decision(
        statuses=[s.status for s in getattr(ref, "steps", ())],
        shard_failures=list(getattr(ref, "shard_failures", ()) or ()),
        other_failures=list(getattr(ref, "other_failures", ()) or ()),
        sharded_ok=dict(getattr(ref, "sharded_ok", {}) or {}),
        skipped_steps=list(getattr(ref, "skipped_for_partial", ()) or ()),
    )


def _verify_offer(ref: Any, vfail: list[dict[str, Any]]) -> dict[str, Any] | None:
    statuses = [s.status for s in getattr(ref, "steps", ())]
    if any(s == "CANCELLED" for s in statuses):
        return None
    v_ids = {vf.get("step_id") for vf in vfail if vf.get("step_id")}
    v_labels = {vf.get("step_label") for vf in vfail if vf.get("step_label")}
    non_verify_other = [
        x for x in (getattr(ref, "other_failures", ()) or ()) if x not in v_ids and x not in v_labels
    ]
    non_verify_shards = [
        sf for sf in (getattr(ref, "shard_failures", ()) or ())
        if not ((sf.get("label") in v_labels) if (sf.get("label") and v_labels) else (sf.get("step_id") in v_ids))
    ]
    if non_verify_other or non_verify_shards:
        return None
    failed_entries = _verify_failed_entries(vfail)
    failed_checks = _flatten_failed_checks(vfail)
    sharded_ok = dict(getattr(ref, "sharded_ok", {}) or {})
    can_exclude = (
        all(f.get("sample_key") for f in failed_entries)
        and all(sharded_ok.get(f["step_id"], 0) > 0 for f in failed_entries)
    )
    options = [ACCEPT]
    if can_exclude:
        options.append(EXCLUDE)
    return {
        "kind": "verify",
        "step_id": str(vfail[0].get("step_id") or ""),
        "failed_checks": failed_checks,
        "failed": failed_entries,
        "skipped_steps": sorted(set(getattr(ref, "skipped_for_partial", ()) or ())),
        "options": options,
    }


def _verify_failed_entries(vfail: list[dict[str, Any]]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for vf in vfail:
        checks = vf.get("failed_checks") or ()
        msg = "; ".join(f"{c.get('id')}: {c.get('reason')}" for c in checks)[:500]
        entries.append({
            "step_id": str(vf.get("step_id") or ""),
            "label": str(vf.get("step_label") or vf.get("step_id") or ""),
            "sample_key": vf.get("sample_key"),
            "error_code": "VERIFY_FAILED",
            "error_message": msg or "verify checks failed",
        })
    return entries


def _flatten_failed_checks(vfail: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for vf in vfail:
        for chk in vf.get("failed_checks") or ():
            out.append({
                "step_id": vf.get("step_id"),
                "sample_key": vf.get("sample_key"),
                "verify_json": vf.get("verify_json"),
                **chk,
            })
    return out


def check_decision(
    state: str,
    rows: list[dict[str, Any]],
    action: str,
    *,
    exclude: list[str] | None = None,
    expect_pass: int,
    valid_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Validate a run decision purely from DB facts before applying state transitions."""
    from topdown_agent.runtime import run_table as _rt

    if action not in ACTIONS:
        raise _rt.DecisionError(DECISION_INVALID, f"unknown decision: {action}", 400)
    want = sorted(set(exclude or ()))
    if state != _rt.NEEDS_DECISION:
        return _check_repeat(state, rows, action, want, expect_pass, _rt)
    offer = _rt.pending_offer(rows)
    if offer is None:
        raise _rt.DecisionError(DECISION_INVALID, "no pending offer record", 400)
    now_pass = _rt.current_pass(rows)
    if expect_pass != now_pass:
        raise _rt.DecisionError(DECISION_ALREADY_TAKEN, "decision already taken", 409)
    offered = offer["payload"]
    _validate_action_payload(action, want, offered, rows, valid_keys, _rt)
    return {"repeat": False, "pass": now_pass, "offered": offered, "excluded": want}


def _check_repeat(
    state: str, rows: list[dict[str, Any]], action: str, want: list[str],
    expect_pass: int, rt: Any,
) -> dict[str, Any]:
    last = next((x for x in reversed(rows) if x["kind"] == "decided"), None)
    if (
        state == rt.RUNNING
        and last is not None
        and last["pass_no"] == expect_pass
        and last["action"] == action
        and sorted((last["payload"] or {}).get("exclude") or []) == want
    ):
        return {"repeat": True, "pass": expect_pass + 1, "excluded": want}
    raise rt.DecisionError(DECISION_NOT_PENDING, "run is not waiting for decision", 409)


def _validate_exclude_payload(
    want: list[str], offered: dict[str, Any], rows: list[dict[str, Any]],
    valid_keys: set[str] | None, rt: Any,
) -> None:
    if valid_keys is not None and not set(want) <= valid_keys:
        unknown = ", ".join(sorted(set(want) - valid_keys))
        raise rt.DecisionError(DECISION_INVALID, f"unknown excluded samples: {unknown}", 400)
    failed_keys = {f["sample_key"] for f in offered.get("failed", []) if f.get("sample_key")}
    if not failed_keys <= set(want):
        missing = ", ".join(sorted(failed_keys - set(want)))
        raise rt.DecisionError(DECISION_INCOMPLETE, f"exclude missing failed samples: {missing}", 400)
    if valid_keys is not None and not (valid_keys - set(want) - rt.excluded_so_far(rows)):
        raise rt.DecisionError(DECISION_EMPTY, "no remaining samples after exclusion", 400)


def _validate_action_payload(
    action: str, want: list[str], offered: dict[str, Any],
    rows: list[dict[str, Any]], valid_keys: set[str] | None, rt: Any,
) -> None:
    opts = offered.get("options") or ()
    if action == ACCEPT:
        if want:
            raise rt.DecisionError(DECISION_INVALID, "accept_and_continue does not accept exclude", 400)
        if ACCEPT not in opts:
            raise rt.DecisionError(DECISION_INVALID, "accept_and_continue is not offered", 400)
        return
    if action == RETRY:
        if want:
            raise rt.DecisionError(DECISION_INVALID, "retry_failed does not accept exclude", 400)
        if offered.get("kind") == "verify" and RETRY not in opts:
            raise rt.DecisionError(DECISION_INVALID, "retry_failed is not offered", 400)
        return
    if EXCLUDE not in opts:
        raise rt.DecisionError(DECISION_INVALID, "exclude_and_continue is not offered", 400)
    _validate_exclude_payload(want, offered, rows, valid_keys, rt)
