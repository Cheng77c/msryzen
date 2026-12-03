"""Goal DSL for Auto-Sweep Runner.

See docs/superpowers/specs/2026-05-17-auto-sweep-runner-design.md (removed in X-TIDY1; see git history) §3.2.

Atomic goals:
- threshold:   metric op value
- comparative: metric op (baseline_id * (1 + delta_pct/100))
- plateau:     no_improvement(metric, cycles=K, eps)
- exploratory: discovered(novel_param_combos, N)

Composite: all (AND) / any (OR), nestable.

Each goal exposes evaluate(state) -> bool and progress_pct(state) -> float in [0, 100].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol


class GoalState(Protocol):
    """Read-only state surface a goal evaluates against."""

    def get_metric(self, name: str) -> float | None:
        """Current best value of `name` on this dataset. None if not yet observed."""

    def get_baseline(self, baseline_id: str) -> float | None:
        """Registered baseline value. None if not found."""

    def get_metric_history(self, name: str, k: int) -> list[float]:
        """Last up-to-k cycles' best values, oldest first."""

    def novel_combos_discovered(self) -> int: ...


_NUM_OPS = {">=", ">", "<=", "<", "=="}


def _eval_op(value: float, op: str, target: float) -> bool:
    if op == ">=": return value >= target
    if op == ">":  return value > target
    if op == "<=": return value <= target
    if op == "<":  return value < target
    if op == "==": return value == target
    raise ValueError(f"Unsupported op: {op}")


def _progress_toward(value: float, op: str, target: float) -> float:
    """Map (value, op, target) → [0, 100]. 100 means goal met."""
    if target == 0:
        return 100.0 if _eval_op(value, op, target) else 0.0
    if op in (">=", ">"):
        return min(100.0, max(0.0, (value / target) * 100.0))
    if op in ("<=", "<"):
        # Lower is better — invert: progress = how close we are below target
        return min(100.0, max(0.0, (target / value) * 100.0)) if value > 0 else 100.0
    # ==
    return 100.0 if _eval_op(value, op, target) else 0.0


@dataclass(frozen=True, slots=True)
class GoalThreshold:
    metric: str
    op: Literal[">=", ">", "<=", "<", "=="]
    value: float

    def evaluate(self, state: GoalState) -> bool:
        v = state.get_metric(self.metric)
        return v is not None and _eval_op(v, self.op, self.value)

    def progress_pct(self, state: GoalState) -> float:
        v = state.get_metric(self.metric)
        return 0.0 if v is None else _progress_toward(v, self.op, self.value)


@dataclass(frozen=True, slots=True)
class GoalComparative:
    metric: str
    op: Literal[">=", ">"]
    baseline_id: str
    delta_pct: float  # e.g. 5.0 = +5% over baseline

    def _target(self, state: GoalState) -> float | None:
        b = state.get_baseline(self.baseline_id)
        return None if b is None else b * (1.0 + self.delta_pct / 100.0)

    def evaluate(self, state: GoalState) -> bool:
        v = state.get_metric(self.metric)
        t = self._target(state)
        return v is not None and t is not None and _eval_op(v, self.op, t)

    def progress_pct(self, state: GoalState) -> float:
        v = state.get_metric(self.metric)
        t = self._target(state)
        if v is None or t is None:
            return 0.0
        return _progress_toward(v, self.op, t)


@dataclass(frozen=True, slots=True)
class GoalPlateau:
    metric: str
    cycles: int
    eps: float  # relative improvement threshold (e.g. 0.01 = 1%)

    def evaluate(self, state: GoalState) -> bool:
        hist = state.get_metric_history(self.metric, self.cycles + 1)
        if len(hist) <= self.cycles:
            return False
        baseline = hist[0]
        if baseline == 0:
            return all(h == 0 for h in hist[1:])
        for v in hist[1:]:
            if abs(v - baseline) / abs(baseline) >= self.eps:
                return False
        return True

    def progress_pct(self, state: GoalState) -> float:
        hist = state.get_metric_history(self.metric, self.cycles + 1)
        if len(hist) <= 1:
            return 0.0
        # Fraction of recent cycles that were flat
        baseline = hist[0]
        flat = 0
        for v in hist[1:]:
            if baseline == 0:
                if v == 0:
                    flat += 1
            elif abs(v - baseline) / abs(baseline) < self.eps:
                flat += 1
        return min(100.0, (flat / self.cycles) * 100.0)


@dataclass(frozen=True, slots=True)
class GoalExploratory:
    target: Literal["novel_param_combos"]
    n: int

    def evaluate(self, state: GoalState) -> bool:
        return state.novel_combos_discovered() >= self.n

    def progress_pct(self, state: GoalState) -> float:
        return min(100.0, (state.novel_combos_discovered() / self.n) * 100.0) if self.n > 0 else 100.0


@dataclass(frozen=True, slots=True)
class GoalNone:
    """No goal: the run ends on convergence or on its budget, never on a target."""

    def evaluate(self, state: GoalState) -> bool:
        return False

    def progress_pct(self, state: GoalState) -> float:
        return 0.0


Atomic = GoalThreshold | GoalComparative | GoalPlateau | GoalExploratory | GoalNone


@dataclass(frozen=True, slots=True)
class GoalAll:
    children: tuple["Goal", ...]

    def evaluate(self, state: GoalState) -> bool:
        return all(c.evaluate(state) for c in self.children)

    def progress_pct(self, state: GoalState) -> float:
        # AND: bottleneck child drives progress
        return min((c.progress_pct(state) for c in self.children), default=0.0)


@dataclass(frozen=True, slots=True)
class GoalAny:
    children: tuple["Goal", ...]

    def evaluate(self, state: GoalState) -> bool:
        return any(c.evaluate(state) for c in self.children)

    def progress_pct(self, state: GoalState) -> float:
        # OR: closest child drives progress
        return max((c.progress_pct(state) for c in self.children), default=0.0)


Goal = Atomic | GoalAll | GoalAny


def parse_goal(node: dict[str, Any] | None) -> Goal:
    """Recursive descent parser. Accepts the goal sub-tree of a run config YAML;
    ``None`` (the goal left out) is a run without a target."""
    if node is None:
        return GoalNone()
    if not isinstance(node, dict) or len(node) != 1:
        raise ValueError(f"Goal node must be a single-key dict, got: {node!r}")
    (key, val), = node.items()

    if key == "threshold":
        op = val["op"]
        if op not in _NUM_OPS:
            raise ValueError(f"threshold.op must be one of {_NUM_OPS}, got {op!r}")
        return GoalThreshold(metric=val["metric"], op=op, value=float(val["value"]))

    if key == "comparative":
        op = val["op"]
        if op not in (">=", ">"):
            raise ValueError(f"comparative.op must be '>=' or '>', got {op!r}")
        return GoalComparative(
            metric=val["metric"],
            op=op,
            baseline_id=val["baseline_id"],
            delta_pct=float(val["delta_pct"]),
        )

    if key == "plateau":
        cycles = int(val["cycles"])
        if cycles < 1:
            raise ValueError(f"plateau.cycles must be >= 1, got {cycles}")
        return GoalPlateau(metric=val["metric"], cycles=cycles, eps=float(val["eps"]))

    if key == "exploratory":
        target = val["target"]
        if target != "novel_param_combos":
            raise ValueError(f"exploratory.target unsupported: {target!r}")
        n = int(val["n"])
        if n < 1:
            raise ValueError(f"exploratory.n must be >= 1, got {n}")
        return GoalExploratory(target=target, n=n)

    if key == "all":
        if not isinstance(val, list) or not val:
            raise ValueError("'all' requires a non-empty list of child goals")
        return GoalAll(children=tuple(parse_goal(c) for c in val))

    if key == "any":
        if not isinstance(val, list) or not val:
            raise ValueError("'any' requires a non-empty list of child goals")
        return GoalAny(children=tuple(parse_goal(c) for c in val))

    raise ValueError(f"Unknown goal key: {key!r}")
