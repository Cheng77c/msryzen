"""How a tab run is summed up — one rule, used by the live path (``AgentAdapter``) and by the
restart path (``JobManager.recover_tab_runs``), so they cannot drift apart (DEC-012c §7).

A run nothing executes any more is judged by L3 §2.3: a step that really failed makes it
FAILED; else a step the user cancelled makes it CANCELLED; else every step done is COMPLETED;
anything else was interrupted (INTERRUPTED). A FAILED step whose error code says the backend
stopped (``INTERRUPTED``) or lost it (``LOST``) is no failure of the run.

Pure: no I/O.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

#: A step in one of these states failed the run.
FAILED_STEP_STATES = frozenset({"FAILED", "SUBMIT_FAILED"})
#: The summary word of a run that was interrupted (L3 §2.2), and of a step that was.
INTERRUPTED = "INTERRUPTED"
#: Error codes of a FAILED node that did not fail: the backend stopped, or lost the run.
INTERRUPTION_CODES = frozenset({"INTERRUPTED", "LOST"})
#: Recorded for a step the interrupted run never got to.
SKIPPED = "SKIPPED"
_FINISHED = frozenset({"COMPLETED", "CANCELLED"}) | FAILED_STEP_STATES


def step_word(status: str, error_code: str | None) -> str:
    """The word a step counts as in its run's summary: an interrupted FAILED node is INTERRUPTED."""
    return INTERRUPTED if status == "FAILED" and error_code in INTERRUPTION_CODES else status


def aggregate_tab_status(step_statuses: Iterable[str], *, failed_at: str | None = None) -> str:
    """``COMPLETED``, ``CANCELLED``, ``FAILED`` or ``INTERRUPTED`` for a tab run whose runner
    returned (statuses as :func:`step_word` gives them).

    A step that failed makes the run FAILED; otherwise a step the user cancelled makes it
    CANCELLED; otherwise a step the backend interrupted makes it INTERRUPTED. The workflow
    runner also stops with ``failed_at`` set after a cancelled step, so ``failed_at`` alone
    still means FAILED, and so does a step the returned runner never ran or finished.
    """
    states = list(step_statuses)
    if any(s in FAILED_STEP_STATES for s in states):
        return "FAILED"
    if any(s == "CANCELLED" for s in states):
        return "CANCELLED"
    if any(s == INTERRUPTED for s in states):
        return INTERRUPTED
    if failed_at is not None:
        return "FAILED"
    if any(s != "COMPLETED" for s in states):
        return "FAILED"
    return "COMPLETED"


def cancelled_tab_status(node_statuses: Iterable[str]) -> str:
    """The summary of a run whose runner the user cancelled, from its nodes' states.

    The same rule as :func:`aggregate_tab_status`, so a step that failed before
    the cancel keeps the run FAILED instead of being rewritten to CANCELLED. A
    node not finished yet was cancelled by this very request; a run cancelled
    before it recorded any node is CANCELLED too.
    """
    states = ["CANCELLED" if s not in _FINISHED else s for s in node_statuses]
    return aggregate_tab_status([*states, "CANCELLED"])


def _ownerless_verdict(words: list[str]) -> str:
    """L3 §2.3 for a run with no executor: a real failure, a cancel, all done, else interrupted."""
    if any(w in FAILED_STEP_STATES for w in words):
        return "FAILED"
    if any(w == "CANCELLED" for w in words):
        return "CANCELLED"
    if words and all(w == "COMPLETED" for w in words):
        return "COMPLETED"
    return INTERRUPTED


def recovered_tab_verdict(
    manifest: Mapping[str, Any] | None,
    nodes: Mapping[str, tuple[str, str | None]],
) -> tuple[str, list[dict[str, Any]]]:
    """``(status, steps)`` for a tab run whose runner is gone (L3 §2.3).

    ``manifest`` is the workflow's ``<base>/.run/run.json``; ``nodes`` maps node id to its
    ``(status, error_code)`` now. ``steps`` are the manifest's steps with the state each ended
    in: a step with no node, still PENDING, never ran → SKIPPED. Without a manifest the run's
    nodes are its steps.
    """
    if not manifest or not manifest.get("steps"):
        return _ownerless_verdict([step_word(*v) for v in nodes.values()]), []
    steps: list[dict[str, Any]] = []
    words: list[str] = []
    for entry in manifest["steps"]:
        e = dict(entry)
        node_id = e.get("node_id")
        word = None
        if e.get("status") == "REUSED":
            # A step a partial rerun took over from an earlier identical run: its
            # node (if any) belongs to another group. Done, as far as this run goes.
            e["status"] = "COMPLETED"
        elif node_id and node_id in nodes:
            e["status"] = nodes[node_id][0]
            word = step_word(*nodes[node_id])
        elif not node_id and e.get("status") == "PENDING":
            e["status"] = SKIPPED
        steps.append(e)
        # an entry the user excluded in a decision (P3-A4) is no failure of the run (N4)
        if not e.get("excluded"):
            words.append(word or e.get("status", SKIPPED))
    # every entry excluded by a decision: nothing of the run is left unfinished
    return (_ownerless_verdict(words) if words else "COMPLETED"), steps
