"""RunController — state machine + cycle loop for the Auto-Sweep Runner.

See design §4 (state machine) + §5 (six-stage cycle).

This module implements the cycle scaffold with stub stages. Real stage
implementations (P4) plug in via the Stage protocol without touching the
controller. Risk assessment + fallback (P2) plug in via assess_proposal()
on the stages — also out of scope here.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

logger = logging.getLogger(__name__)

from topdown_agent.runtime import run_io
from topdown_agent.runtime.experimentalist.stages.execute_io import (
    anchor_scopes, collect_run_roots, existing_file_beneath,
    resolve_run_anchors, run_controller_scope, write_sweep_outputs,
)
from topdown_agent.service import beneath_io

from .checkpoint import ENGINE_VERSION, CheckpointManager, RunState
from .config import RunConfig
from .evidence import IDENTITY_RULE
from .goal_dsl import GoalState
from .steering import finish_requested
from .store import ExperimentalistStore
from .stages.llm._metric import OPTIMIZE_METRIC
from .trials import Ledger, config_fingerprint, normalize
from .trials import annotation_record, selection_annotation_fields

#: The trial trajectory written next to results.json when a run ends.
TRAJECTORY_FILE = "trajectory.tsv"
TRAJECTORY_INCUMBENT_NOTE = (
    "incumbent: whether the trial replaced the incumbent of that moment when it was scored; it is "
    "not the final adoption, see adopted_config in this file."
)
TRAJECTORY_COLUMNS = ("cycle", "trial_id", "split", "role", "metric", "incumbent")


# Stage protocol — six concrete impls land in stages/*.py (P4).

def _trial_record(trial: Any, *, roots: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Config summary, score and result table of one trial, as recorded."""
    tsv = existing_file_beneath(trial.result_tsv, roots=roots)
    changed = {t: p for t, p in normalize(trial.config).items() if p}
    return {
        "trial_id": trial.trial_id, "role": trial.role, "split": trial.split,
        "score": trial.score(OPTIMIZE_METRIC), "config": changed or "default", "result_tsv": tsv,
        **annotation_record(trial),
    }


def best_scoring_trial_record(
    trials: list[dict[str, Any]], incumbent_id: str | None,
    adopted_config: dict | None, verification: dict | None,
    *, roots: tuple[Path, ...] = (),
) -> dict[str, Any] | None:
    """The highest-scoring selection-split trial and whether the run adopted it.

    The incumbent is not the raw maximum (a higher score must also pass the paired
    test), and what the run adopts after verification may differ from both, so the
    three are recorded separately. ``not_adopted_reason`` only repeats what the
    run recorded; None when nothing was recorded.
    """
    ledger = Ledger(trials)
    inc = ledger.get(incumbent_id)
    if inc is None:
        return None
    def _score(t: Any) -> float | None:
        v = t.score(OPTIMIZE_METRIC)
        return v if isinstance(v, (int, float)) and math.isfinite(v) else None

    pool = [t for t in ledger.all() if t.split == inc.split and t.status == "ok"
            and _score(t) is not None and t.role in ("baseline", "candidate")]
    if not pool:
        return None
    top = max(_score(t) for t in pool)
    tied = [t for t in pool if _score(t) == top]
    verification = verification or {}
    # An empty adopted_config is "nothing adopted" unless the run decided on the defaults.
    has_adopted = isinstance(adopted_config, dict) and (
        bool(adopted_config) or verification.get("decision") == "default")
    adopted_fp = config_fingerprint(normalize(adopted_config)) if has_adopted else None
    # Ties: the adopted config wins, then the incumbent, then the earliest trial.
    best = next((t for t in tied if adopted_fp is not None and t.fingerprint == adopted_fp),
                next((t for t in tied if t.trial_id == inc.trial_id), tied[0]))
    adopted = adopted_fp is not None and adopted_fp == best.fingerprint
    rec = _trial_record(best, roots=roots)
    rec["is_incumbent"] = best.trial_id == inc.trial_id
    rec["adopted"] = bool(adopted)
    if not adopted:
        reason = None
        if best.trial_id == inc.trial_id:
            reason = verification.get("reason")
        elif "not adopted as incumbent" in (best.note or ""):
            reason = best.note
        elif best.paired.get("p_gain") is not None:
            reason = ("not supported by the paired comparison on the selection split "
                      f"(gained {best.paired.get('gained')}, lost {best.paired.get('lost')}, "
                      f"p_gain {best.paired.get('p_gain')})")
        rec["not_adopted_reason"] = reason if isinstance(reason, str) and reason else None
    return rec


class Stage(Protocol):
    name: str

    async def run(
        self,
        state: RunState,
        prior_output: Any,
    ) -> "StageOutput": ...


@dataclass(slots=True)
class StageOutput:
    proposals: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StubStage:
    """No-op stage that records its invocation. Used by tests + P0-P3."""
    name: str
    return_value: StageOutput = field(default_factory=StageOutput)
    invocations: list[int] = field(default_factory=list)  # cycle_ids seen

    async def run(self, state: RunState, prior_output: Any) -> StageOutput:
        self.invocations.append(state.cycle_id)
        return self.return_value


@dataclass(slots=True)
class RunStateGoalAdapter:
    """Adapts RunState + baselines into the GoalState protocol used by goal_dsl."""
    state: RunState
    baselines: dict[str, float] = field(default_factory=dict)

    def get_metric(self, name: str) -> float | None:
        return self.state.best_metric_values.get(name)

    def get_baseline(self, baseline_id: str) -> float | None:
        return self.baselines.get(baseline_id)

    def get_metric_history(self, name: str, k: int) -> list[float]:
        """Last k cycles' best values — one entry per cycle, not per candidate.

        Execute appends once per candidate, so a plateau goal reading that list
        sees an exploratory probe's low score as a large swing and resets. The
        controller records each cycle's best at the cycle boundary; inferring the
        boundary from a count instead failed on a run whose cycles held differing
        numbers of candidates, leaving the fold a no-op.
        """
        recorded = self.state.metric_history.get(PER_CYCLE_BEST_KEY)
        if isinstance(recorded, list) and recorded:
            return [float(v) for v in recorded][-k:]
        return [float(v) for v in self.state.metric_history.get(name, [])][-k:]

    def novel_combos_discovered(self) -> int:
        return self.state.novel_combos_discovered


class RunControllerError(Exception):
    """Base for controller-level errors."""


class WallBudgetExhausted(Exception):
    """A search reached the run's remaining wall-clock budget."""


class InvalidTransitionError(RunControllerError):
    """Attempted an illegal state transition."""


# Cycle-level termination reasons — caller pattern-matches these.
class CycleStop:
    GOAL_MET = "goal_met"
    BUDGET_EXHAUSTED = "budget_exhausted"
    WALL_CLOCK_HIT = "wall_clock_hit"
    #: Reached `--max-cycles`. Distinct from WALL_CLOCK_HIT, which the loop used
    #: to return for both: fifteen benchmark runs were reported as having run out
    #: of time while their wall was still hours away.
    CYCLE_CAP_HIT = "cycle_cap_hit"
    HARD_WALL_HIT = "hard_wall_hit"
    DEGRADED_LIMIT = "degraded_limit"
    USER_REQUESTED = "user_requested"
    #: The user asked to conclude: stop exploring, verify, adopt. Unlike
    #: USER_REQUESTED (pause/abort) this one leaves a conclusion behind.
    FINISH_REQUESTED = "finish_requested"
    #: The baseline carried too few identifications to tune on; the run keeps
    #: the defaults without spending a reasoning cycle.
    DEPTH_GATE = "depth_gate"
    #: The default configuration could not be scored, so nothing can be compared.
    BASELINE_FAILED = "baseline_failed"
    #: Every block of the schedule is exhausted: nothing left worth measuring.
    CONVERGED = "converged"


#: The exploration never gives up more than this share of the wall budget to
#: the verification held back for the end.
MAX_VERIFY_RESERVE_SHARE = 0.5
#: How many of the latest cycles the time-left estimate averages.
RECENT_CYCLES = 3


#: The stage every verification search runs again; the stages upstream of it leave an
#: artifact per configuration on disk, which a later search of that configuration reuses.
SEARCH_STAGE = "toppic"
#: Trials that run alone, on every core; the candidates of one round run at once.
_SOLO_ROLES = ("baseline", "verify", "final")


def _sharing(trials: list[Any], trial: Any) -> int:
    """How many trials shared the cores while ``trial`` was measured: the candidates of one
    round run at once, each with physical_cores // n threads (ExecuteStage._thread_args)."""
    if trial.role in _SOLO_ROLES:
        return 1
    return max(1, sum(1 for t in trials if t.cycle_id == trial.cycle_id and t.split == trial.split
                      and t.role not in _SOLO_ROLES))


def _solo_seconds(trials: list[Any], trial: Any, stage: str) -> float:
    """A stage's recorded seconds brought back to a run on every core, as the verification
    runs: the threads scale linearly with the share of the cores. A trial whose round
    mates are not in the ledger keeps its recorded seconds."""
    return trial.cost_seconds.get(stage, 0.0) / _sharing(trials, trial)


def candidate_search_seconds(state: RunState) -> float:
    """The most a measured candidate's search has cost on every core: what the verification
    of a candidate that becomes the incumbent in the next round is assumed to need."""
    from .trials import Ledger
    trials = Ledger(state.trials).all()
    return max((_solo_seconds(trials, t, SEARCH_STAGE) for t in trials if t.role not in _SOLO_ROLES),
               default=0.0)


def verification_estimate_hours(state: RunState, *, validation: str, final_full_run: bool,
                                candidate_search_s: float = 0.0) -> float:
    """Wall hours the end-of-run verification needs, from what the run's own searches cost.

    Held-out verification searches the baseline and the incumbent on the second half and the
    adopted configuration once on all spectra (about two half searches), each alone on every
    core; a candidate's cost recorded while it shared the cores is counted at its solo cost.
    ``candidate_search_s`` is the solo search cost of a candidate that may still become the
    incumbent (the next round's). Only the search stage runs again: an upstream stage the
    incumbent shares with the baseline, or whose output the incumbent's own trial left on disk
    (as every candidate's does), is reused and costs nothing; any other counts once, at the
    baseline's cost. 0 when the baseline's cost was not recorded or no verification is
    configured.
    """
    if validation != "holdout" or not state.baseline_id:
        return 0.0
    from .trials import Ledger, normalize
    ledger = Ledger(state.trials)
    trials = ledger.all()
    base = ledger.get(state.baseline_id)
    if base is None:
        return 0.0
    inc = ledger.get(state.incumbent_id) or base
    b = base.cost_seconds.get(SEARCH_STAGE, 0.0)
    i = _solo_seconds(trials, inc, SEARCH_STAGE) or b     # an unrecorded cost is taken as the baseline's
    i = max(i, candidate_search_s)
    seconds = b + i + (2 * max(b, i) if final_full_run else 0.0)
    base_cfg, inc_cfg = normalize(base.config), normalize(inc.config)
    for stage, cost in base.cost_seconds.items():
        if stage == SEARCH_STAGE or inc_cfg.get(stage) == base_cfg.get(stage):
            continue
        if not inc.artifact.get(f"{stage}_key"):
            seconds += cost
    return seconds / 3600.0


def next_block_hours(state: RunState) -> float:
    """What one round of the block the schedule moves to next costs: that block's stage and
    every stage downstream of it, at the baseline's (solo) cost, for each of the latest
    round's candidates. They run at once with the cores dealt out among them, so a round
    of n takes about n solo runs."""
    s = state.scheduler or {}
    order, block = list(s.get("order") or []), s.get("block")
    if not state.baseline_id or block not in order or block in (s.get("exhausted") or []):
        return 0.0
    from .trials import Ledger
    ledger = Ledger(state.trials)
    base = ledger.get(state.baseline_id)
    if base is None:
        return 0.0
    trials = ledger.all()
    latest = [t for t in trials if t.role not in _SOLO_ROLES and t.cycle_id == state.cycle_id]
    width = _sharing(trials, latest[0]) if latest else 1
    return width * sum(base.cost_seconds.get(t, 0.0) for t in order[:order.index(block) + 1]) / 3600.0


def wall_clock_view(state: RunState, *, max_wall_hours: float, verify_hours: float) -> dict[str, Any]:
    """Used / remaining wall hours and what the recent cycles suggest is left."""
    recent = [h for h in state.cycle_wall_hours[-RECENT_CYCLES:] if h > 0]
    avg = sum(recent) / len(recent) if recent else None
    used = state.wall_clock_hours_used
    remaining = max_wall_hours - used
    explore_left = max(0.0, remaining - verify_hours)
    return {
        "used_hours": round(used, 3),
        "max_hours": max_wall_hours,
        "remaining_hours": round(remaining, 3),
        "avg_recent_cycle_hours": round(avg, 3) if avg is not None else None,
        "est_cycles_left": int(explore_left // avg) if avg else None,
        "verify_estimate_hours": round(verify_hours, 3),
        "as_of_cycle": state.cycle_id,
    }


#: Where the controller records one best value per completed cycle.
PER_CYCLE_BEST_KEY = "_per_cycle_best"


def per_cycle_bests(raw: list[float], candidates_per_cycle: int) -> list[float]:
    """Fold a per-candidate metric history into one best value per cycle.

    Retained for reading histories written before the controller recorded cycle
    boundaries; new runs use PER_CYCLE_BEST_KEY, which does not have to guess.
    """
    if not raw:
        return []
    step = max(1, candidates_per_cycle)
    return [max(raw[i:i + step]) for i in range(0, len(raw), step)]


def record_cycle_best(state: Any, metric: str, candidates: int) -> None:
    """Append this cycle's best metric value, taken from its own candidates.

    Called at the cycle boundary so the plateau goal reads one value per cycle
    regardless of how many candidates each cycle happened to run.
    """
    if candidates <= 0:
        return                      # degraded cycle produced no measurement
    values = state.metric_history.get(metric) or []
    window = [float(v) for v in values[-candidates:]]
    if not window:
        return
    state.metric_history.setdefault(PER_CYCLE_BEST_KEY, []).append(max(window))


def degradation_record(stage_name: str, exc: BaseException) -> "StageOutput":
    """Render a stage failure as a persistable StageOutput.

    A degraded cycle used to leave the reason in the log only, so the run's own
    record showed a gap where the cycle had been.
    """
    return StageOutput(
        summary=f"degraded at {stage_name}: {exc!r}",
        metadata={
            "failed_stage": stage_name,
            "error_type": type(exc).__name__,
            "error": str(exc),
        },
    )


class RunController:
    """Owns one sweep run's lifecycle. Single-process; not thread-safe."""

    def __init__(
        self,
        config: RunConfig,
        store: ExperimentalistStore,
        checkpoint_mgr: CheckpointManager,
        stages: list[Stage],
        baselines: dict[str, float] | None = None,
        output_dir: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if len(stages) != 6:
            raise ValueError(f"Expected 6 stages (gap/hyp/des/acq/exec/refl), got {len(stages)}")
        self.config = config
        self.store = store
        self.checkpoint = checkpoint_mgr
        self.stages = stages
        self.baselines = baselines or {}
        self.output_dir = output_dir
        self._state: RunState = RunState(run_id=config.run_id, cycle_id=0)
        self._budget = config.make_budget()
        self._degraded_streak = 0
        self._pause_requested = asyncio.Event()
        self._abort_requested = asyncio.Event()
        self._clock = clock
        self._wall_mark: float | None = None
        self._baseline_budget_exhausted = False
        self._resumed_cycle_id: int | None = None
        self._workspace_root: Path | None = None

    # ---- introspection ----
    @property
    def run_state(self) -> RunState:
        return self._state

    @property
    def cycle_id(self) -> int:
        return self._state.cycle_id

    def goal_adapter(self) -> RunStateGoalAdapter:
        return RunStateGoalAdapter(state=self._state, baselines=self.baselines)

    # ---- lifecycle ----
    async def create(self) -> None:
        """Persist initial sweep_runs row in CREATED state."""
        import json
        await self.store.insert_run(
            self.config.run_id,
            json.dumps(self.config.to_serializable_dict(), default=str),
            state="CREATED",
            # Persist the absolute output dir so any reader (agent or API server)
            # resolves logs/results via _dir_for(row) instead of guessing from its
            # own outputs_root — the two disagree when STUDIO_WORKSPACE is unset.
            outputs_dir=str(self.output_dir) if self.output_dir else None,
            # Persist owning thread so the panel can scope runs per-thread
            # (list_runs filters thread_id = ? OR IS NULL).
            thread_id=self.config.thread_id,
        )

    # Reasons that transition to COMPLETED on loop exit.
    _COMPLETED_REASONS = frozenset({
        CycleStop.GOAL_MET,
        CycleStop.BUDGET_EXHAUSTED,
        CycleStop.WALL_CLOCK_HIT,
        CycleStop.CYCLE_CAP_HIT,
        CycleStop.HARD_WALL_HIT,
        CycleStop.DEPTH_GATE,
        CycleStop.CONVERGED,
        CycleStop.FINISH_REQUESTED,
    })

    def _tick_wall(self) -> float:
        """Add the hours worked since the last tick to the run's wall clock.

        Only time between ticks counts, and the first tick of a process starts at
        `start()`, so time a run spent paused or down is never charged.
        """
        now = self._clock()
        delta = 0.0 if self._wall_mark is None else max(0.0, (now - self._wall_mark) / 3600.0)
        self._wall_mark = now
        self._state.wall_clock_hours_used += delta
        self._budget.used_wall_clock_hours = self._state.wall_clock_hours_used
        return delta

    def _remaining_wall_seconds(self) -> float:
        elapsed = 0.0 if self._wall_mark is None else max(0.0, self._clock() - self._wall_mark)
        return max(0.0, (self._budget.max_wall_clock_hours - self._state.wall_clock_hours_used) * 3600 - elapsed)

    def _verify_hours(self, next_round: bool = False) -> float:
        """The verification estimate; ``next_round`` also counts a candidate of the next round
        becoming the incumbent, which is what admitting that round has to leave room for."""
        return verification_estimate_hours(
            self._state, validation=self.config.validation,
            final_full_run=self.config.final_full_run,
            candidate_search_s=candidate_search_seconds(self._state) if next_round else 0.0)

    def _verify_reserve_hours(self, next_round: bool = False) -> float:
        return min(self._verify_hours(next_round),
                   MAX_VERIFY_RESERVE_SHARE * self._budget.max_wall_clock_hours)

    def _budget_spent(self) -> bool:
        """A hard wall is reached, or the next cycle (the recent ones, or a round of the block the
        schedule moves to, whichever is longer) would eat into the time held back for the
        verification as it would stand if that cycle's candidate became the incumbent."""
        b = self._budget
        recent = [h for h in self._state.cycle_wall_hours[-RECENT_CYCLES:] if h > 0]
        # A round of the block the schedule moves to can cost far more than the recent ones.
        next_cycle = max(sum(recent) / len(recent) if recent else 0.0, next_block_hours(self._state))
        reserve = self._verify_reserve_hours(next_round=True)
        if reserve <= 0:                    # nothing to keep back: only the hard wall ends it
            return b.any_hard_wall_hit
        return b.any_hard_wall_hit or (
            b.used_wall_clock_hours + reserve + next_cycle >= b.max_wall_clock_hours)

    async def start(self, max_cycles: int | None = None) -> str:
        """Enter the cycle loop. Returns a CycleStop reason when loop exits."""
        self._workspace_root = await run_io.resolve_workspace_root(self.store, self.config.thread_id)
        with run_controller_scope(self._workspace_root, self.output_dir, self.stages):
            await self.store.mark_started(self.config.run_id)
            # A pause or abort can arrive between admission and mark_started.
            row = await self.store.get_run(self.config.run_id)
            if row and row.get("state") in {"PAUSED", "ABORTED"}:
                return CycleStop.USER_REQUESTED
            self._budget.used_cpu_hours = self._state.cpu_hours_used     # a resumed run starts from its checkpoint
            self._budget.used_wall_clock_hours = self._state.wall_clock_hours_used
            self._wall_mark = self._clock()
            self._baseline_budget_exhausted = False
            for stage in self.stages:
                set_budget = getattr(stage, "set_wall_budget", None)
                if set_budget is not None:
                    set_budget(self._remaining_wall_seconds)
            resuming_finalization = bool(self._state.finalize_reason)
            reason = self._state.finalize_reason or await self._bootstrap()
            if reason is None:
                reason = await self._cycle_loop(max_cycles)
            if reason in self._COMPLETED_REASONS:
                # The user asked for this conclusion, so it is verified whatever is left of
                # the budget; any other end verifies only if the remaining wall hours cover it.
                self._tick_wall()
                need = self._verify_reserve_hours()     # the same measure the exploration kept back
                # A budget no larger than the verification estimate leaves nothing to explore with:
                # the capped reserve would pretend the verification fits.
                fits = (self._budget.wall_remaining_hours >= need
                        and self._budget.max_wall_clock_hours > self._verify_hours())
                self._state.verify_allowed = (
                    reason == CycleStop.FINISH_REQUESTED or need <= 0 or fits)
                if self._baseline_budget_exhausted:
                    self.checkpoint.save(self._state)
                else:
                    await self._finalize()
            elif reason == CycleStop.DEGRADED_LIMIT:
                if not resuming_finalization:
                    self._state.finalize_reason = reason
                    self._tick_wall()
                    self._budget.used_cpu_hours = self._state.cpu_hours_used
                    self.checkpoint.save(self._state)
                await self._finalize_degraded(resuming=resuming_finalization)
            if self.output_dir is not None:
                self._write_results(reason or CycleStop.USER_REQUESTED)
            if reason in self._COMPLETED_REASONS:
                await self.store.update_run_state(
                    self.config.run_id, "COMPLETED", finished_at=True, expected_state="RUNNING",
                )
            elif reason == CycleStop.DEGRADED_LIMIT and await self._read_external_state() != "ABORTED":
                await self.store.update_run_state(
                    self.config.run_id, "ABORTED", finished_at=True, expected_state="RUNNING",
                )
            return reason or CycleStop.USER_REQUESTED

    async def _finalize_degraded(self, *, resuming: bool = False) -> None:
        """Conclude a comparable selection after exploration itself has failed."""
        from .trials import config_fingerprint, normalize

        state = self._state
        ledger = Ledger(state.trials)
        base, inc = ledger.get(state.baseline_id), ledger.get(state.incumbent_id)
        if self._abort_requested.is_set() or await self._read_external_state() == "ABORTED":
            state.verification = {"decision": "unverified", "reason": "user aborted before verification"}
        elif self.config.validation != "holdout":
            state.verification = {"decision": "unverified", "reason": "no comparable holdout configured"}
        elif base is None or base.status != "ok" or base.pfm is None or base.split != "A":
            state.verification = {"decision": "unverified", "reason": "no valid selection baseline"}
        elif inc is None or inc.status != "ok" or inc.pfm is None or inc.split != "A":
            state.verification = {"decision": "unverified", "reason": "no valid selection incumbent"}
        elif state.comparability_uncertain:
            state.verification = {"decision": "unverified", "reason": "selection is not comparable"}
        elif config_fingerprint(normalize(base.config)) == config_fingerprint(normalize(inc.config)):
            state.adopted_config = base.config
            state.verification = {"decision": "default", "reason": "no configuration beat the baseline during selection",
                                  "baseline_config": base.config, "incumbent_config": inc.config,
                                  **selection_annotation_fields(base, inc)}
        else:
            self._tick_wall()
            # The exploration reserve is capped; the actual conclusion must fit
            # the full estimated cost in the original budget.
            need = 0.0 if resuming else self._verify_hours()
            fits = (self._budget.wall_remaining_hours >= need
                    and self._budget.used_cpu_hours + need <= self._budget.max_cpu_hours
                    and not self._budget.any_hard_wall_hit)
            state.verify_allowed = fits
            await self._finalize(degraded=True)
            return
        self.checkpoint.save(state)

    async def _degraded_search_guard(self, estimated_hours: float) -> str:
        self._tick_wall()
        self._budget.used_cpu_hours = self._state.cpu_hours_used
        if self._abort_requested.is_set() or await self._read_external_state() == "ABORTED":
            return "not verified: user aborted during verification"
        if (self._budget.any_hard_wall_hit
                or self._budget.wall_remaining_hours < estimated_hours
                or self._budget.max_cpu_hours - self._budget.used_cpu_hours < estimated_hours):
            return "not verified: the remaining budget is insufficient for the next search"
        return ""

    def _checkpoint_finalization(self) -> None:
        self._tick_wall()
        self._budget.used_cpu_hours = self._state.cpu_hours_used
        self.checkpoint.save(self._state)

    async def _bootstrap(self) -> str | None:
        """Measure the baseline before the first reasoning cycle (stages that
        implement `bootstrap`). Returns DEPTH_GATE when the baseline is too
        shallow to tune on, else None."""
        for stage in self.stages:
            hook = getattr(stage, "bootstrap", None)
            if hook is None:
                continue
            try:
                info = await hook(self._state)
            except WallBudgetExhausted:
                self._baseline_budget_exhausted = True
                self._state.verification = {"decision": "unverified", "reason": "wall-clock budget exhausted during baseline search"}
                self._tick_wall()
                self.checkpoint.save(self._state)
                return CycleStop.BUDGET_EXHAUSTED
            except Exception as exc:  # noqa: BLE001
                logger.error("bootstrap failed: %r", exc)
                self._state.verification = {"decision": "error", "reason": f"baseline: {exc}"}
                self.checkpoint.save(self._state)
                if await self._read_external_state() != "ABORTED":
                    await self.store.update_run_state(
                        self.config.run_id, "ABORTED", finished_at=True, expected_state="RUNNING",
                    )
                return CycleStop.BASELINE_FAILED
            logger.info("bootstrap: %s", info)
            self._tick_wall()
            self.checkpoint.save(self._state)
        if self._state.depth_gate_tripped:
            logger.info("depth gate: baseline too shallow to tune — keeping defaults")
            return CycleStop.DEPTH_GATE
        return None

    async def _finalize(self, *, degraded: bool = False) -> None:
        """Verify and adopt (stages that implement `finalize`). A failure here is
        recorded, never raised: the run's measurements stand without it."""
        for stage in self.stages:
            hook = getattr(stage, "finalize", None)
            if hook is None:
                continue
            set_guard = getattr(stage, "set_finalize_guard", None)
            if set_guard is not None:
                set_guard(self._degraded_search_guard if degraded else None)
            set_checkpoint = getattr(stage, "set_finalize_checkpoint", None)
            if set_checkpoint is not None:
                set_checkpoint(self._checkpoint_finalization if degraded else None)
            try:
                info = await hook(self._state)
                logger.info("finalize: %s", {k: v for k, v in info.items()
                                             if k not in ("incumbent_config", "baseline_config")})
            except WallBudgetExhausted:
                self._state.verification = {"decision": "unverified", "reason": "wall-clock budget exhausted during verification"}
            except Exception as exc:  # noqa: BLE001
                logger.warning("finalize failed: %r", exc)
                self._state.verification = {"decision": "error", "reason": repr(exc)}
            finally:
                if set_guard is not None:
                    set_guard(None)
                if set_checkpoint is not None:
                    set_checkpoint(None)
        self._tick_wall()
        self.checkpoint.save(self._state)

    def _budget_before_search_note(self, reason: str) -> str | None:
        """Said in the results when the wall budget ran out before the first search round."""
        if reason not in (CycleStop.BUDGET_EXHAUSTED, CycleStop.WALL_CLOCK_HIT, CycleStop.HARD_WALL_HIT):
            return None
        if self._state.cycle_id > 0:
            return None
        from .trials import Ledger
        base = Ledger(self._state.trials).get(self._state.baseline_id)
        used = (f"已用 {self._state.wall_clock_hours_used:.2f} h"
                f"（预算 {self._budget.max_wall_clock_hours:.2f} h")
        keep = "保留默认参数；需要调参请用更长的预算另起一次运行。"
        if base is not None and base.status == "ok" and base.pfm is not None:
            verify = self._verify_hours()
            return (f"基线已完成，但剩余预算不够做验证并开始搜索：{used}"
                    + (f"，验证约需 {verify:.2f} h" if verify > 0 else "") + f"）。{keep}")
        done = sorted(k for k, v in (base.cost_seconds if base else {}).items() if v > 0)
        return (f"预算不足以完成基线：{used}），基线已完成的阶段："
                f"{'、'.join(done) if done else '无'}。{keep}")

    def _write_results(self, reason: str) -> None:
        """Write structured run results + candidate-modifications to the output
        dir, so SweepManager.get_results / get_candidate_modifications can read
        them cross-process (FR-6 / P5). Best-effort."""
        candidates: dict[str, Any] = {}
        for s in self.stages:
            acc = getattr(s, "open_search", None)
            if acc is not None:
                candidates = acc.report()
                break
        from .trials import Ledger
        ledger = Ledger(self._state.trials)
        best = ledger.get(self._state.incumbent_id)
        verification = self._state.verification or {}
        final = ledger.get(verification.get("final_trial_id"))
        # Its own guard: a failed trajectory must not keep results.json from being written.
        trajectory_error = None
        try:
            self._write_trajectory()
        except Exception as exc:  # noqa: BLE001
            logger.warning("write_trajectory failed: %r", exc)
            trajectory_error = repr(exc)
        run_roots = collect_run_roots(self.output_dir, self.stages)
        final_result_tsv = (
            existing_file_beneath(final.result_tsv, roots=run_roots, anchor=self._workspace_root)
            if final is not None else None
        )
        results = {
            "run_id": self.config.run_id,
            "mode": self.config.mode,
            "stop_reason": reason,
            "degradation": self._state.degradation or None,
            "outcome_note": self._budget_before_search_note(reason),
            "cycles": self._state.cycle_id,
            "wall_clock_hours_used": round(self._state.wall_clock_hours_used, 4),
            "max_wall_clock_hours": self.config.budget_max_wall_clock_hours,
            "best_metric_values": self._state.best_metric_values,
            "best_params": self._state.best_params,
            "best_config": self._state.best_config,
            # What the run adopts after verification — may be the defaults even
            # when a selection-set winner exists.
            "adopted_config": self._state.adopted_config or None,
            "verification": self._state.verification or None,
            # The run's result: the adopted configuration searched on all
            # spectra. None when there is no such search (it failed, or the run
            # stopped before finalizing) — never the selection-half score.
            "final": {
                "pfm": final.pfm if final.status == "ok" else None,
                "status": final.status,
                "split": final.split,
                "trial_id": final.trial_id,
                "config": final.config,
                "decision": verification.get("decision"), **annotation_record(final),
                "diagnostics": dict(final.diagnostics),
                "work_dir": final.work_dir,
                "result_tsv": final_result_tsv,
            } if final is not None else None,
            "selection_split": best.split if best is not None else None,
            # Highest-scoring selection trial and the baseline, apart from the
            # incumbent/adopted ``best_config``/``adopted_config`` above.
            "best_scoring_trial": best_scoring_trial_record(
                self._state.trials, self._state.incumbent_id,
                self._state.adopted_config, verification, roots=run_roots),
            "baseline_trial": (_trial_record(base_t, roots=run_roots) if (base_t := ledger.get(
                self._state.baseline_id)) is not None else None),
            "n_trials": len(self._state.trials),
            "trajectory_file": None if trajectory_error else str(self.output_dir / TRAJECTORY_FILE),
            **({"trajectory_error": trajectory_error} if trajectory_error else {}),
            "trajectory_incumbent_note": TRAJECTORY_INCUMBENT_NOTE,
            "proteoform_identity_rule": IDENTITY_RULE,
            "diagnostic_metrics_best": dict(best.diagnostics) if best is not None else {},
            "diagnostic_metrics_last": {
                k: v[-1] for k, v in self._state.diagnostic_metrics.items() if v
            },
        }
        try:
            write_sweep_outputs(self.output_dir, results, candidates, anchor=self._workspace_root)
        except Exception as exc:  # noqa: BLE001
            logger.warning("write_results failed: %r", exc)

    def _write_trajectory(self) -> None:
        """One row per scored trial, in the order they ran: the run's search path, the
        held-out checks and the final full-data row."""
        lines = ["\t".join(TRAJECTORY_COLUMNS)]
        for t in Ledger(self._state.trials).all():
            lines.append("\t".join((
                str(t.cycle_id), t.trial_id, t.split, t.role,
                "" if t.pfm is None else f"{t.pfm:g}", "1" if t.incumbent else "0")))
        with anchor_scopes(resolve_run_anchors(self._workspace_root, self.output_dir)):
            beneath_io.ensure_root_dir(self.output_dir)
            beneath_io.write_text_atomic(
                self.output_dir, TRAJECTORY_FILE, "\n".join(lines) + "\n", mode=0o644,
            )

    async def request_pause(self) -> None:
        self._pause_requested.set()

    async def request_abort(self) -> None:
        self._abort_requested.set()

    async def resume_from_checkpoint(self) -> None:
        """Load latest checkpoint into in-memory state (call before start())."""
        loaded = self.checkpoint.load_latest()
        if loaded is not None:
            if loaded.run_id != self.config.run_id:
                raise RunControllerError(
                    f"checkpoint run {loaded.run_id!r} does not match configured run {self.config.run_id!r}"
                )
            if loaded.engine < ENGINE_VERSION and loaded.cycle_id > 0:
                raise RunControllerError(
                    f"run {self.config.run_id} was checkpointed by an older sweep engine "
                    f"(engine={loaded.engine}); it has no trial ledger and cannot be resumed "
                    f"on engine {ENGINE_VERSION}. Start a new run instead."
                )
            self._state = loaded
        self._resumed_cycle_id = self._state.cycle_id + 1

    async def _check_cycle_stop(self) -> str | None:
        if self._abort_requested.is_set():
            await self.store.update_run_state(
                self.config.run_id, "ABORTED", finished_at=True, expected_state="RUNNING",
            )
            return CycleStop.USER_REQUESTED
        if self._pause_requested.is_set():
            await self.store.update_run_state(self.config.run_id, "PAUSED", expected_state="RUNNING")
            return CycleStop.USER_REQUESTED
        if await self._read_external_state() in ("ABORTED", "PAUSED"):
            return CycleStop.USER_REQUESTED
        if self.output_dir is not None and finish_requested(self.output_dir):
            return CycleStop.FINISH_REQUESTED
        return CycleStop.BUDGET_EXHAUSTED if self._budget_spent() else None

    # ---- cycle loop ----
    async def _cycle_loop(self, max_cycles: int | None) -> str:
        cycle_cap = max_cycles if max_cycles is not None else 10**9

        while self._state.cycle_id < cycle_cap:
            if (stop := await self._check_cycle_stop()) is not None:
                return stop

            # Advance cycle counter
            self._state.cycle_id += 1
            await self.store.insert_cycle(
                self.config.run_id, self._state.cycle_id, status="ok",
            )

            # Pick up any human steering directives injected since the last cycle
            # (FR-13, non-blocking). Gap/Design read them from state.
            if self.output_dir is not None:
                from .steering import read_steering
                directives = read_steering(self.output_dir)
                if directives:
                    self._state.metric_history["_steering"] = directives  # type: ignore[assignment]

            logger.info("cycle %d START", self._state.cycle_id)
            cycle_status, prior_output = "ok", None
            budget_exhausted = False
            try:
                for stage_order, stage in enumerate(self.stages):
                    stage_name = getattr(stage, "name", type(stage).__name__)
                    logger.info("  stage: %s", stage_name)
                    out = await stage.run(self._state, prior_output)
                    prior_output = out
                    await self._persist_stage_output(stage_order=stage_order, stage_name=stage_name, out=out)
            except WallBudgetExhausted:
                budget_exhausted = True
                prior_output = StageOutput(summary="wall-clock budget exhausted during search")
            except Exception as exc:  # noqa: BLE001 — controller swallows + degrades
                cycle_status = "degraded"
                prior_output = degradation_record(stage_name, exc)
                self._state.degradation = {"cycle": self._state.cycle_id, **prior_output.metadata}
                # Persist it: a degraded cycle aborts the stage loop, so without
                # this the database holds nothing after the failing stage and the
                # cycle is invisible to every later reader.
                await self._persist_stage_output(
                    stage_order=stage_order, stage_name=stage_name,
                    out=prior_output,
                )
                logger.warning("cycle %d degraded: %r", self._state.cycle_id, exc)

            # NFR-4: sync measured tool CPU-time into the budget (hard wall is
            # checked at the next cycle boundary).
            self._budget.used_cpu_hours = self._state.cpu_hours_used
            self._state.cycle_wall_hours.append(self._tick_wall())
            del self._state.cycle_wall_hours[:-20]
            # FR-1 L2: persist effective-FDR anomaly flag to the DB (notify-only).
            if self._state.comparability_uncertain:
                await self.store.update_run_flags(
                    self.config.run_id, comparability_uncertain=True,
                )

            best = max(
                self._state.best_metric_values.values(), default=None,
            )
            resuming_cycle = self._state.cycle_id == self._resumed_cycle_id
            await self.store.finish_cycle(
                self.config.run_id, self._state.cycle_id,
                status=cycle_status,
                stage_outputs={"last_summary": getattr(prior_output, "summary", "")},
                best_metric_value=best,
                replace=resuming_cycle,
            )
            if resuming_cycle:
                self._resumed_cycle_id = None
            logger.info(
                "cycle %d END status=%s best=%s",
                self._state.cycle_id, cycle_status, best,
            )

            # Atomic checkpoint at cycle boundary
            self.checkpoint.save(self._state)

            if budget_exhausted:
                return CycleStop.BUDGET_EXHAUSTED

            # Degraded streak watchdog — LLM-only: persistent stage failures
            # (e.g. LLMCallFailed from an unavailable LLM) surface as degraded
            # cycles. After the streak limit, abort gracefully — no one is
            # waiting to resume in unattended mode (notify-only philosophy).
            if cycle_status == "degraded":
                self._degraded_streak += 1
                if self._degraded_streak >= 3:
                    logger.error(
                        "degraded streak limit hit at cycle %d — aborting",
                        self._state.cycle_id,
                    )
                    return CycleStop.DEGRADED_LIMIT
            else:
                self._degraded_streak = 0

            # Goal check at cycle end
            if self.config.goal.evaluate(self.goal_adapter()):
                return CycleStop.GOAL_MET
            from .scheduler import converged
            if converged(self._state):
                return CycleStop.CONVERGED

        # Loop exited because the caller's --max-cycles was reached.
        return CycleStop.CYCLE_CAP_HIT

    async def _persist_stage_output(
        self, *, stage_order: int, stage_name: str, out: "StageOutput",
    ) -> None:
        """Persist one StageOutput into cycle_stage_outputs (migration 005).

        Best-effort: a DB failure here must NOT abort the cycle — log + move on.
        """
        meta = dict(out.metadata or {})
        try:
            await self.store.insert_stage_output(
                run_id=self.config.run_id,
                cycle_id=self._state.cycle_id,
                stage_order=stage_order,
                stage_name=stage_name,
                summary=out.summary or "",
                metadata=meta,
                fallback_used=bool(meta.get("fallback_used", False)),
                fallback_reason=meta.get("fallback_reason"),
                fallback_from=meta.get("fallback_from"),
                replace=(self._state.cycle_id == self._resumed_cycle_id),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "persist_stage_output(%s, cycle=%d) failed: %r — continuing",
                stage_name, self._state.cycle_id, exc,
            )

    async def _read_external_state(self) -> str | None:
        """Cross-process signal check — another CLI may have set state."""
        row = await self.store.get_run(self.config.run_id)
        return None if row is None else row["state"]

    # ---- test helpers ----
    def _set_metric(self, name: str, value: float) -> None:
        """Used by tests + by stages in P4 (will move to stage internals)."""
        self._state.best_metric_values[name] = value
        self._state.metric_history.setdefault(name, []).append(value)



async def await_hitl_or_timeout(
    *,
    store: ExperimentalistStore,
    run_id: str,
    timeout_seconds: float = 1800.0,  # spec §7: 30 minutes
    poll_interval: float = 5.0,
) -> str:
    """Poll the run's state until it leaves AWAITING_APPROVAL or timeout hits.

    Returns:
      'user_resolved' if state changes away from AWAITING_APPROVAL (or row gone)
      'auto_resolved' if timeout expires while state is still AWAITING_APPROVAL

    Spec §7: 30min timeout → controller picks lowest-risk plan and marks
    auto_resolved. This helper only signals the timing; the plan selection
    is done by the caller (which has the proposal list).

    Note: full integration into the cycle loop (RiskAssessor → AWAITING_APPROVAL
    transition → call this helper → resolve) is deferred along with the v3
    HITL UI; this helper is the building block.
    """
    deadline = asyncio.get_event_loop().time() + timeout_seconds
    while asyncio.get_event_loop().time() < deadline:
        row = await store.get_run(run_id)
        if row is None:
            return "user_resolved"  # row gone, treat as resolved
        if row["state"] != "AWAITING_APPROVAL":
            return "user_resolved"
        await asyncio.sleep(poll_interval)
    return "auto_resolved"
