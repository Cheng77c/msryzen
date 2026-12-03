"""The one-line verdict on a canvas tab's runs, for ``/dag-tab-status`` (``run_summary``).

Pure functions over what ``api/trees.py`` has already read; nothing here touches a store.
The wording is not made here: ``error_code`` is passed through as the English code and the
user-facing short label is the frontend's (i18n) — ``FAILURE_CODES`` lists the codes a node
can carry today, so the frontend table has a list to cover.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from topdown_agent.service import dag_status

#: The codes a failed step can carry today (job manager, claiming judgement, submit refusal).
#: The frontend owns the label of each; a code outside this list still travels as it is.
FAILURE_CODES: tuple[str, ...] = (
    "NON_ZERO_EXIT", "OUTPUT_VALIDATION_FAILED", "EXECUTION_ERROR", "LOST", "CANCELLED",
    "SUBMIT_FAILED",
)

REASON_MAX = 80

#: ``body["tab_state"]`` (dag_status.project) -> summary status word. A state with no
#: honest counterpart (``unknown``, ``skipped``, ``partial``) gives ``None``, not a guess.
_STATUS = {
    "idle": "not_run", "not_run": "not_run",
    "queued": "running", "running": "running", "cancelling": "running",
    "needs_decision": "running",
    "completed": "completed",
    "failed": "failed",
    "interrupted": "interrupted",
    "cancelled": "cancelled",
}


def history_row(run: dict) -> dict:
    """A tab run in the shape the run history has always answered with (D-024): why it ended
    and the steps that never got a node ride in ``metadata``."""
    out = {k: v for k, v in run.items() if k not in ("end_reason", "step_errors")}
    extra = {k: run[k] for k in ("end_reason", "step_errors") if run.get(k)}
    if extra:
        out["metadata"] = {**(run.get("metadata") or {}), **extra}
    return out


def status_of(tab_state: str | None) -> str | None:
    return _STATUS.get(tab_state or "")


def reason_of(message: Any) -> str | None:
    """The first non-empty line of the tool's words, cut to ``REASON_MAX`` characters."""
    if not isinstance(message, str):
        return None
    line = next((ln.strip() for ln in message.splitlines() if ln.strip()), "")
    if not line:
        return None
    return line if len(line) <= REASON_MAX else line[:REASON_MAX - 1] + "…"


def _base(key: str) -> str:
    shard = dag_status.shard_key(key)
    return shard[0] if shard else key


def step_order(steps: list[dict], edges: list[dict]) -> list[str]:
    """Step ids parents-first; ties and anything a cycle leaves keep their listed order."""
    ids = [s["step_id"] for s in steps if isinstance(s, dict) and isinstance(s.get("step_id"), str)]
    parents: dict[str, set[str]] = {sid: set() for sid in ids}
    for e in edges or []:
        if not isinstance(e, dict):
            continue
        src = e.get("from") or e.get("src")
        dst = e.get("to") or e.get("dst")
        if src in parents and dst in parents and src != dst:
            parents[dst].add(src)
    order: list[str] = []
    pending = list(ids)
    while pending:
        ready = next((sid for sid in pending if not (parents[sid] - set(order))), None)
        if ready is None:       # a cycle: keep what is left in listed order
            order.extend(pending)
            break
        order.append(ready)
        pending.remove(ready)
    return order


def counts(steps: dict[str, dict], draft_steps: dict[str, Any] | None) -> tuple[int, int, int]:
    """``(total, completed, failed)`` per step, a sharded step counted once (its aggregate state)."""
    by_base: dict[str, str] = {}
    for key, step in steps.items():
        by_base.setdefault(_base(key), step.get("state"))
    drafts = [k for k in (draft_steps or {}) if k not in by_base]
    return (len(by_base) + len(drafts),
            sum(1 for s in by_base.values() if s == "completed"),
            sum(1 for s in by_base.values() if s == "failed"))


def first_failure(steps: dict[str, dict], order: list[str],
                  label_of: Callable[[str], str]) -> dict | None:
    """The first failed step in ``order`` (a step not in it comes after, by id)."""
    failed: dict[str, dict] = {}
    for key, step in steps.items():
        if step.get("state") != "failed":
            continue
        own = step.get("status") in ("FAILED", "SUBMIT_FAILED")     # the shard that failed itself
        if _base(key) not in failed or own:
            failed[_base(key)] = step
    if not failed:
        return None
    rank = {sid: i for i, sid in enumerate(order)}
    sid = min(failed, key=lambda s: (rank.get(s, len(rank)), s))
    step = failed[sid]
    return {"step_id": sid, "label": label_of(sid),
            "error_code": step.get("error_code"), "reason": reason_of(step.get("error_message"))}


def _signature(step: dict) -> tuple:
    import json
    return (step.get("tool"),
            json.dumps(step.get("params") or {}, sort_keys=True, default=str),
            json.dumps(step.get("inputs") or {}, sort_keys=True, default=str),
            step.get("map_over"))


def modified_since_run(run_steps: list[dict] | None, tab_steps: list[dict] | None) -> bool | None:
    """Whether a step the run was planned with has since been changed or removed in the tab.

    Compared per step the run carried (tool, params, inputs, map_over): a run of a part of the
    tab (scope) is not "modified" by steps it never had; layout is not part of it. ``None`` when
    either side is missing — no frozen plan (a run from before plans were kept) or no tab.
    """
    if not run_steps or tab_steps is None:
        return None
    now = {s.get("step_id"): s for s in tab_steps if isinstance(s, dict)}
    for s in run_steps:
        if not isinstance(s, dict):
            continue
        cur = now.get(s.get("step_id"))
        if cur is None or _signature(cur) != _signature(s):
            return True
    return False


def summarize(*, body: dict, run_row: dict | None, run_index: int, run_count: int,
              order: list[str], label_of: Callable[[str], str],
              run_steps: list[dict] | None, tab_steps: list[dict] | None) -> dict | None:
    """``run_summary`` of one ``/dag-tab-status`` body; ``None`` for a closed tab."""
    if body.get("tab_closed"):
        return None
    steps = body.get("steps") or {}
    total, completed, failed = counts(steps, body.get("draft_steps"))
    status = status_of(body.get("tab_state"))
    return {
        "run_index": run_index, "run_count": run_count,
        "status": status,
        "finished_at": (run_row or {}).get("finished_at"),
        "steps_total": total, "steps_completed": completed, "steps_failed": failed,
        "first_failure": first_failure(steps, order, label_of) if failed else None,
        "modified_since_run": (None if status in (None, "not_run")
                               else modified_since_run(run_steps, tab_steps)),
    }


def run_item(nodes: list[Any], step_errors: dict | None, snapshot: dict | None,
             label_of: Callable[[str], str]) -> dict:
    """Counts and first failure of ONE run, for an item of ``/dag-tab-runs``.

    ``nodes`` are the run's nodes (the newest of a step speaks for it, a sharded step is one
    step), ``step_errors`` the steps that never got a node (``runs`` metadata), ``snapshot`` the
    run's frozen ``{steps, edges}`` (its step list and order)."""
    newest: dict[str, Any] = {}
    for n in sorted(nodes, key=lambda n: str(n.submitted_at or "")):
        key = (n.metadata or {}).get("workflow_step_id")
        if isinstance(key, str) and key and n.status != "DATASET":
            newest[key] = n
    steps: dict[str, dict] = {
        k: {"state": dag_status.NODE_STATES.get(n.status, "unknown"), "status": n.status,
            "error_code": n.error_code, "error_message": n.error_message}
        for k, n in newest.items()}
    for key, e in (step_errors or {}).items():
        if key not in steps and isinstance(e, dict):
            failed = e.get("status") in ("SUBMIT_FAILED", "FAILED")
            steps[key] = {"state": "failed" if failed else "skipped", "status": e.get("status"),
                          "error_code": e.get("status"), "error_message": e.get("error")}
    by_base: dict[str, list[str]] = {}
    for key, s in steps.items():
        by_base.setdefault(_base(key), []).append(s["state"])
    for key, s in steps.items():            # a sharded step has one verdict, as /dag-tab-status
        s["state"] = dag_status.aggregate(by_base[_base(key)], shards=True)
    defs = [s for s in ((snapshot or {}).get("steps") or []) if isinstance(s, dict)]
    planned = {s["step_id"] for s in defs if isinstance(s.get("step_id"), str)}
    total = len(planned | set(by_base))
    failed = sum(1 for sts in by_base.values() if dag_status.aggregate(sts, shards=True) == "failed")
    done = sum(1 for sts in by_base.values() if dag_status.aggregate(sts, shards=True) == "completed")
    return {"steps_total": total, "steps_completed": done, "steps_failed": failed,
            "first_failure": first_failure(steps, step_order(defs, (snapshot or {}).get("edges") or []),
                                           label_of) if failed else None}
