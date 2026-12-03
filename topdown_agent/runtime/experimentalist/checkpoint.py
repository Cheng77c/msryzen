"""CheckpointManager — atomic per-cycle state snapshots for crash recovery.

See design §9.3. SQLite is the source of truth; the checkpoint files are
human-inspectable summaries written atomically at each cycle boundary.

A run is considered "resumable" iff the SQLite `sweep_runs` row exists and
state == 'RUNNING'. The latest checkpoint file tells us cycle_id + in-flight
proposals; the full data is queried from SQLite tables.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io

#: Bumped when RunState stops being readable by the running engine.
ENGINE_VERSION = 3


@dataclass(slots=True)
class RunState:
    """In-memory state for a running sweep, snapshotted per cycle."""
    run_id: str
    cycle_id: int                                  # currently active or just-completed cycle
    best_metric_values: dict[str, float] = field(default_factory=dict)
    # Toppic op_args that achieved the current best metric; finalize surfaces
    # this as the run's "best configuration". Backward-compatible default for
    # checkpoints written before this field existed.
    best_params: dict[str, Any] = field(default_factory=dict)
    metric_history: dict[str, list[float]] = field(default_factory=dict)
    # Full per-cycle diagnostic metrics (FR-11). NOT optimization targets —
    # only PFM@1%FDR (best_metric_values) drives the agent; these are steering
    # signals the reasoning stages read.
    diagnostic_metrics: dict[str, list[float]] = field(default_factory=dict)
    # Set True when a cycle's effective FDR looks off (near-0 ID / >1.5%) — the
    # controller propagates it to the DB so status surfaces it (FR-1 L2).
    comparability_uncertain: bool = False
    novel_combos_discovered: int = 0
    in_flight_proposal_ids: list[str] = field(default_factory=list)
    scratch_entry_count: int = 0
    cpu_hours_used: float = 0.0
    #: Hours the run was actually working (paused time is not counted); persisted
    #: at every cycle boundary so a resumed run carries it over.
    wall_clock_hours_used: float = 0.0
    #: Wall hours of each completed cycle, for the time-left estimate.
    cycle_wall_hours: list[float] = field(default_factory=list)
    #: False when too little wall budget is left to run the held-out verification;
    #: the finalizer then reports the result as unverified instead of skipping it quietly.
    verify_allowed: bool = True
    hours_since_last_user_response: float = 0.0
    # ---- engine 3: the trial ledger and what hangs off it ----
    #: 3 for runs whose state is the ledger below; 0 for checkpoints written
    #: before it existed (not resumable on this engine).
    engine: int = ENGINE_VERSION
    #: Every scored configuration (`trials.Trial.to_dict()`), in execution order.
    trials: list[dict[str, Any]] = field(default_factory=list)
    baseline_id: str | None = None
    incumbent_id: str | None = None
    #: Per-tool configuration of the incumbent, `{"topfd": {...}, "toppic": {...}}`.
    best_config: dict[str, dict[str, Any]] = field(default_factory=dict)
    depth_gate_tripped: bool = False
    #: Block-coordinate schedule for joint sweeps (scheduler.BlockScheduler).
    scheduler: dict[str, Any] = field(default_factory=dict)
    #: Held-out verification and the adoption decision, written at finalize.
    verification: dict[str, Any] = field(default_factory=dict)
    finalize_reason: str = ""
    #: Last failed exploration cycle, kept alongside any later verification.
    degradation: dict[str, Any] = field(default_factory=dict)
    adopted_config: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Measured, model-free evidence the reasoning stages read (e.g. the
    #: baseline's precursor mass error, evidence.mass_error_evidence).
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json_dict(cls, d: dict[str, Any]) -> "RunState":
        d = dict(d)
        d.setdefault("engine", 0)          # written before the ledger existed
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


class CheckpointManager:
    """Publishes and reads per-cycle snapshots under outputs/<run-id>/checkpoints/."""

    def __init__(self, output_dir: Path) -> None:
        self._out = Path(output_dir)
        self._dir = self._out / "checkpoints"

    def save(self, state: RunState) -> Path:
        beneath_io.ensure_root_dir(self._out)
        name = f"cycle_{state.cycle_id:05d}.json"
        payload = json.dumps(state.to_json_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n"
        beneath_io.write_text_atomic(self._out, f"checkpoints/{name}", payload, mkdir_parents=True, sync=True)
        return self._dir / name

    def load_latest(self) -> RunState | None:
        try:
            entries = beneath_io.listdir(self._out, "checkpoints")
        except (FileNotFoundError, NotADirectoryError):
            return None
        names = sorted(e.name for e in entries if e.name.startswith("cycle_") and e.name.endswith(".json"))
        if not names:
            return None
        data = json.loads(run_io.read_text_beneath(self._out, f"checkpoints/{names[-1]}"))
        return RunState.from_json_dict(data)

    def list_cycles(self) -> list[int]:
        try:
            entries = beneath_io.listdir(self._out, "checkpoints")
        except (FileNotFoundError, NotADirectoryError):
            return []
        out = []
        for e in entries:
            name = e.name
            if not (name.startswith("cycle_") and name.endswith(".json")):
                continue
            try:
                out.append(int(name.removeprefix("cycle_").removesuffix(".json")))
            except ValueError:
                continue
        return sorted(out)

    def delete_cycle(self, cycle_id: int) -> None:
        """Remove one cycle's snapshot file (idempotent). After deletion,
        load_latest returns the previous cycle's state."""
        rel = f"checkpoints/cycle_{cycle_id:05d}.json"
        try:
            beneath_io.stat_beneath(self._out, rel)
            beneath_io.drop_entry(self._out, rel)
        except FileNotFoundError:
            return
