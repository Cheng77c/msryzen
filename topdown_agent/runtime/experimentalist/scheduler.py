"""Which tool's knobs a cycle may change — block-coordinate search over the pipeline.

A joint sweep tunes two stages whose changes cost very different amounts: a
search-engine knob re-runs one search, while a deconvolution knob re-runs the
deconvolution and then the search. Moving both in one plan also makes the result
unattributable. So a cycle varies one block (one tool's knobs) with the other
held at the incumbent, and the schedule decides which block:

- It starts downstream (search stage). Changing it is cheap and leaves the
  expensive upstream artifact untouched — the "lazy upstream" policy of modular
  pipeline optimisation, where the costly early stage moves only when the cheap
  late stage has stopped paying.
- It leaves a block after `patience` cycles without a new incumbent, or after
  `quota` cycles in a row, and moves to the other block.
- A block whose visit ended without any improvement is fruitless; two fruitless
  visits in a row exhaust it. An improvement in the *other* block revives it,
  because the optimum of one stage moves when the other stage's output changes
  (the measured num_shift interaction is exactly that). When every block is
  exhausted the search has converged.

Single-tool sweeps have one block; the same rules then amount to "stop after
2·patience cycles without improvement".
"""
from __future__ import annotations

from typing import Any

from .tool_roles import DECONV_TOOL, VISIT_ORDER

PATIENCE = 2
QUOTA = 4
FRUITLESS_LIMIT = 2

#: Order in which blocks are visited: downstream (cheap) first.
_VISIT_ORDER = VISIT_ORDER


def _init(tools: tuple[str, ...]) -> dict[str, Any]:
    order = [t for t in _VISIT_ORDER if t in tools] or list(tools)
    return {
        "order": order, "block": order[0], "cycles": 0, "stall": 0,
        "improved_in_visit": False,
        "fruitless": {t: 0 for t in order}, "exhausted": [], "log": [],
    }


def configure_initial_order(
    state: Any,
    tools: tuple[str, ...],
    *,
    upstream_first: bool = False,
    reason: str = "",
) -> dict[str, Any]:
    """Initialize scheduler if unset, optionally starting at the upstream deconvolution block."""
    s = state.scheduler
    if s and set(s.get("order", [])) == set(tools):
        return s
    s = _init(tools)
    if upstream_first and DECONV_TOOL in s["order"]:
        s["block"] = DECONV_TOOL
        s["upstream_first"] = True
        msg = f"start {DECONV_TOOL} first: {reason}" if reason else f"start {DECONV_TOOL} first"
        s["log"].append({"cycle": getattr(state, "cycle_id", 0), "event": msg})
    state.scheduler = s
    return s


def current_block(state: Any, tools: tuple[str, ...]) -> str | None:
    """The block this cycle may vary, or None when the search has converged."""
    s = state.scheduler
    if not s or set(s.get("order", [])) != set(tools):
        state.scheduler = s = _init(tools)
    if converged(state):
        return None
    return s["block"]


def converged(state: Any) -> bool:
    s = state.scheduler or {}
    order = s.get("order") or []
    return bool(order) and all(t in s.get("exhausted", []) for t in order)


def record_cycle(state: Any, tools: tuple[str, ...], block: str | None, improved: bool) -> None:
    """Advance the schedule after a cycle's trials are scored."""
    if block is None:
        return
    current_block(state, tools)                  # initialise if needed
    s = state.scheduler
    s["cycles"] += 1
    s["stall"] = 0 if improved else s["stall"] + 1
    if improved:
        s["improved_in_visit"] = True
        s["fruitless"][block] = 0
        if block in s["exhausted"]:
            s["exhausted"].remove(block)
        # The other stages' optima may have moved with this one's output: their
        # fruitless visits were on a background that no longer exists, so the
        # count restarts whether or not they had been retired.
        for other in s["order"]:
            if other == block:
                continue
            if other in s["exhausted"]:
                s["exhausted"].remove(other)
                s["log"].append({"cycle": state.cycle_id, "event": f"revive {other} after {block} improved"})
            s["fruitless"][other] = 0

    if s["stall"] >= PATIENCE or s["cycles"] >= QUOTA:
        _end_visit(state, s, block)


def _end_visit(state: Any, s: dict[str, Any], block: str) -> None:
    if not s["improved_in_visit"]:
        s["fruitless"][block] += 1
        if s["fruitless"][block] >= FRUITLESS_LIMIT and block not in s["exhausted"]:
            s["exhausted"].append(block)
    order = s["order"]
    nxt = block
    for i in range(1, len(order) + 1):
        cand = order[(order.index(block) + i) % len(order)]
        if cand not in s["exhausted"]:
            nxt = cand
            break
    after = nxt if nxt not in s["exhausted"] else "all blocks exhausted"
    s["log"].append({"cycle": state.cycle_id, "event": f"end {block} visit "
                     f"({'improved' if s['improved_in_visit'] else 'fruitless'}) → {after}"})
    s.update(block=nxt, cycles=0, stall=0, improved_in_visit=False)


def exhaust(state: Any, tools: tuple[str, ...], block: str) -> None:
    """The block has no candidate left worth measuring: retire it now."""
    current_block(state, tools)
    s = state.scheduler
    if block not in s["exhausted"]:
        s["exhausted"].append(block)
    s["log"].append({"cycle": state.cycle_id, "event": f"{block} exhausted: no candidate left"})
    _end_visit(state, s, block)


def describe(state: Any) -> str:
    s = state.scheduler or {}
    if not s:
        return "(schedule not started)"
    ex = ", ".join(s.get("exhausted") or []) or "none"
    return (f"active block: {s.get('block')} (cycle {s.get('cycles', 0) + 1} of this visit, "
            f"{s.get('stall', 0)} without improvement); exhausted blocks: {ex}")


__all__ = [
    "PATIENCE", "QUOTA", "configure_initial_order", "current_block",
    "converged", "record_cycle", "exhaust", "describe",
]
