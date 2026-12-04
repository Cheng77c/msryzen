"""Trial tree, MAP-Elites archive, EvidenceLedger, and confined checkpoint I/O."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from topdown_agent.common import jsonio, timeutil
from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io

from .contracts import (
    EvidenceBundle,
    EvidenceRecord,
    JudgeVerdict,
    PipelineSpec,
    TrialNode,
    TrialStatus,
    VerdictKind,
    action_from_dict,
    action_to_dict,
    is_incomparable,
)


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def _evidence_fingerprint(rec: EvidenceRecord) -> str:
    canonical = jsonio.dumps(
        {
            "kind": rec.kind,
            "source_trial_id": rec.source_trial_id,
            "artifact_rel": rec.artifact_rel,
            "payload": rec.payload,
        },
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class EvidenceLedger:
    """Provenance-enforced structured scientific evidence store with deduplication."""

    def __init__(self) -> None:
        self._records: dict[str, EvidenceRecord] = {}
        self._fingerprints: set[str] = set()
        self._order: list[str] = []

    def add(self, record: EvidenceRecord) -> bool:
        """Add an EvidenceRecord if neither its ID nor content fingerprint was recorded."""
        fp = _evidence_fingerprint(record)
        if record.evidence_id in self._records or fp in self._fingerprints:
            return False
        self._records[record.evidence_id] = record
        self._fingerprints.add(fp)
        self._order.append(record.evidence_id)
        return True

    def add_bundle(self, bundle: EvidenceBundle) -> int:
        """Add every unique record from *bundle* and return count added."""
        return sum(1 for rec in bundle.records if self.add(rec))

    def by_kind(self, kind: str) -> tuple[EvidenceRecord, ...]:
        """Return all records matching *kind* in insertion order."""
        return tuple(self._records[eid] for eid in self._order if self._records[eid].kind == kind)

    def by_trial(self, source_trial_id: str) -> tuple[EvidenceRecord, ...]:
        """Return all records originating from *source_trial_id*."""
        return tuple(
            self._records[eid] for eid in self._order if self._records[eid].source_trial_id == source_trial_id
        )

    def all_records(self) -> tuple[EvidenceRecord, ...]:
        """Return all stored records in insertion order."""
        return tuple(self._records[eid] for eid in self._order)

    def fold_context(
        self,
        *,
        max_items: int = 20,
        kinds: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Fold evidence into a bounded, confidence-ordered context list for Policies."""
        kind_set = set(kinds) if kinds else None
        selected = [
            (idx, self._records[eid])
            for idx, eid in enumerate(self._order)
            if kind_set is None or self._records[eid].kind in kind_set
        ]
        selected.sort(key=lambda pair: (-pair[1].confidence, -pair[0]))
        return [
            {
                "evidence_id": rec.evidence_id,
                "kind": rec.kind,
                "source_trial_id": rec.source_trial_id,
                "confidence": rec.confidence,
                "artifact_rel": rec.artifact_rel,
                "payload": dict(rec.payload),
            }
            for _idx, rec in selected[:max_items]
        ]

    def to_dict(self) -> list[dict[str, Any]]:
        """Serialize ledger records to JSON-safe dicts."""
        return [
            {
                "evidence_id": rec.evidence_id,
                "kind": rec.kind,
                "source_trial_id": rec.source_trial_id,
                "payload": _sanitize_json_value(dict(rec.payload)),
                "confidence": rec.confidence,
                "artifact_rel": rec.artifact_rel,
            }
            for rec in self.all_records()
        ]

    @classmethod
    def from_dict(cls, rows: list[dict[str, Any]]) -> EvidenceLedger:
        """Restore an EvidenceLedger from serialized records."""
        ledger = cls()
        for row in rows:
            ledger.add(
                EvidenceRecord(
                    evidence_id=str(row["evidence_id"]),
                    kind=str(row["kind"]),
                    source_trial_id=str(row["source_trial_id"]),
                    payload=dict(row.get("payload") or {}),
                    confidence=float(row["confidence"]),
                    artifact_rel=str(row["artifact_rel"]),
                )
            )
        return ledger


class Archive:
    """MAP-Elites archive tracking best comparable trial_id per behavioral/metric dimension."""

    def __init__(self) -> None:
        self.elites: dict[str, str] = {}
        self.scores: dict[str, float] = {}
        self.higher_is_better: dict[str, bool] = {}

    def consider(
        self,
        trial: TrialNode,
        dimensions: Mapping[str, str],
        *,
        higher_is_better: Mapping[str, bool] | None = None,
    ) -> list[str]:
        """Update elites for *trial* across *dimensions* (dim_name -> metric_key)."""
        if trial.status is not TrialStatus.OK or is_incomparable(trial):
            return []
        dirs = higher_is_better or {}
        updated: list[str] = []
        for dim_name, metric_key in dimensions.items():
            if metric_key not in trial.metrics:
                continue
            val = float(trial.metrics[metric_key])
            if not math.isfinite(val):
                continue
            maximize = bool(dirs.get(dim_name, self.higher_is_better.get(dim_name, True)))
            is_better = dim_name not in self.scores or (
                val > self.scores[dim_name] if maximize else val < self.scores[dim_name]
            )
            if is_better:
                self.elites[dim_name] = trial.trial_id
                self.scores[dim_name] = val
                self.higher_is_better[dim_name] = maximize
                updated.append(dim_name)
        return updated

    def to_dict(self) -> dict[str, Any]:
        """Serialize elites, scores, and optimization directions."""
        return {
            "elites": dict(self.elites),
            "scores": dict(self.scores),
            "higher_is_better": dict(self.higher_is_better),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Archive:
        """Restore an Archive from serialized data."""
        arch = cls()
        arch.elites = {str(k): str(v) for k, v in (data.get("elites") or {}).items()}
        scores: dict[str, float] = {}
        for k, v in (data.get("scores") or {}).items():
            score = float(v)
            if not math.isfinite(score):
                raise ValueError(f"archive score for {k!r} must be finite, got {v!r}")
            scores[str(k)] = score
        arch.scores = scores
        arch.higher_is_better = {str(k): bool(v) for k, v in (data.get("higher_is_better") or {}).items()}
        return arch


def _parse_checkpoint_pipelines(raw_pipes: Any) -> dict[str, dict[str, Any]]:
    if raw_pipes is None:
        return {}
    if not isinstance(raw_pipes, Mapping):
        raise ValueError(f"checkpoint pipelines must be a mapping, got {type(raw_pipes).__name__}")
    parsed: dict[str, dict[str, Any]] = {}
    for pid, raw_pipe in raw_pipes.items():
        if not isinstance(pid, str):
            raise ValueError(f"checkpoint pipeline key must be a string, got {pid!r}")
        spec = PipelineSpec.from_dict(raw_pipe)
        if spec.pipeline_id != pid:
            raise ValueError(f"checkpoint pipeline key {pid!r} mismatches pipeline_id {spec.pipeline_id!r}")
        parsed[spec.pipeline_id] = spec.to_dict()
    return parsed


def _trial_to_dict(trial: TrialNode) -> dict[str, Any]:
    verdict_doc = None
    if trial.verdict is not None:
        verdict_doc = {
            "kind": trial.verdict.kind.value,
            "adopted_by": trial.verdict.adopted_by,
            "stats": _sanitize_json_value(dict(trial.verdict.stats)),
            "reason": trial.verdict.reason,
        }
    finite_metrics = {
        k: float(v) for k, v in trial.metrics.items() if math.isfinite(float(v))
    }
    if is_incomparable(trial) and "incomparable" in trial.metrics:
        inc_val = finite_metrics.get("incomparable")
        if inc_val is None or inc_val <= 0.0:
            finite_metrics["incomparable"] = 1.0
    elapsed = float(trial.elapsed_s)
    return {
        "trial_id": trial.trial_id,
        "parent_id": trial.parent_id,
        "phase": trial.phase,
        "cycle": trial.cycle,
        "split": trial.split,
        "action": _sanitize_json_value(action_to_dict(trial.action)),
        "config": _sanitize_json_value({step: dict(params) for step, params in trial.config.items()}),
        "metrics": finite_metrics,
        "artifacts": dict(trial.artifacts),
        "verdict": verdict_doc,
        "status": trial.status.value,
        "elapsed_s": elapsed if math.isfinite(elapsed) and elapsed >= 0.0 else 0.0,
        "error": trial.error,
        "paired_keys": {k: list(v) for k, v in trial.paired_keys.items()},
        "pipeline_id": trial.pipeline_id,
        "inputs": list(trial.inputs),
        "authorized_file_params": {k: list(v) for k, v in trial.authorized_file_params.items()},
    }


def _trial_from_dict(data: Mapping[str, Any]) -> TrialNode:
    verdict_raw = data.get("verdict")
    verdict = None
    if isinstance(verdict_raw, Mapping):
        verdict = JudgeVerdict(
            kind=VerdictKind(str(verdict_raw["kind"])),
            adopted_by=verdict_raw.get("adopted_by"),
            stats=dict(verdict_raw.get("stats") or {}),
            reason=str(verdict_raw.get("reason") or ""),
        )
    return TrialNode(
        trial_id=str(data["trial_id"]),
        parent_id=data.get("parent_id"),
        phase=str(data["phase"]),
        cycle=int(data["cycle"]),
        split=str(data["split"]),
        action=action_from_dict(dict(data["action"])),
        config={str(k): dict(v) for k, v in (data.get("config") or {}).items()},
        metrics={str(k): float(v) for k, v in (data.get("metrics") or {}).items()},
        artifacts={str(k): str(v) for k, v in (data.get("artifacts") or {}).items()},
        verdict=verdict,
        status=TrialStatus(str(data.get("status", TrialStatus.OK.value))),
        elapsed_s=float(data.get("elapsed_s", 0.0)),
        error=data.get("error"),
        paired_keys={str(k): tuple(str(x) for x in v) for k, v in (data.get("paired_keys") or {}).items()},
        pipeline_id=str(data.get("pipeline_id") or ""),
        inputs=tuple(str(x) for x in (data.get("inputs") or ())),
        authorized_file_params={
            str(k): tuple(str(x) for x in v)
            for k, v in (data.get("authorized_file_params") or {}).items()
        },
    )


class WorldState:
    """Shared trial tree, MAP-Elites archive, evidence ledger, and atomic checkpoint state."""

    def __init__(self, run_id: str, program_name: str) -> None:
        self.run_id = run_id
        self.program_name = program_name
        self.archive = Archive()
        self.evidence = EvidenceLedger()
        self._trials: dict[str, TrialNode] = {}
        self._trial_order: list[str] = []
        self._children: dict[str | None, list[str]] = {}
        self.baseline_id: str | None = None
        self.incumbent_id: str | None = None
        self.phase_incumbents: dict[str, str] = {}
        self.completed_phases: list[str] = []
        self.phase_cycles_used: dict[str, int] = {}
        self.pipelines: dict[str, dict[str, Any]] = {}
        self.steering_notes: list[str] = []
        self.cycle: int = 0
        self.phase: str = ""
        self.degraded_streak: int = 0
        self.degraded_total: int = 0
        self.updated_at: str = timeutil.utcnow()

    @property
    def elites(self) -> dict[str, str]:
        """Read-only view of MAP-Elites mapping (dimension -> trial_id)."""
        return dict(self.archive.elites)

    def add_trial(self, trial: TrialNode) -> None:
        """Append a trial node to the tree, validating parent existence and uniqueness."""
        if trial.trial_id in self._trials:
            raise ValueError(f"duplicate trial_id: {trial.trial_id}")
        if trial.parent_id is not None and trial.parent_id not in self._trials:
            raise ValueError(f"unknown parent_id {trial.parent_id!r} for trial {trial.trial_id!r}")
        self._trials[trial.trial_id] = trial
        self._trial_order.append(trial.trial_id)
        self._children.setdefault(trial.parent_id, []).append(trial.trial_id)
        self.updated_at = timeutil.utcnow()

    def get_trial(self, trial_id: str | None) -> TrialNode | None:
        """Fetch a TrialNode by ID, or None if absent."""
        return self._trials.get(trial_id) if trial_id is not None else None

    def children_of(self, parent_id: str | None) -> tuple[TrialNode, ...]:
        """Return direct child TrialNodes of *parent_id*."""
        return tuple(self._trials[tid] for tid in self._children.get(parent_id, ()))

    def lineage(self, trial_id: str) -> tuple[TrialNode, ...]:
        """Return the root-to-node path ending at *trial_id*."""
        path: list[TrialNode] = []
        cur = self._trials.get(trial_id)
        while cur is not None:
            path.append(cur)
            cur = self._trials.get(cur.parent_id) if cur.parent_id is not None else None
        path.reverse()
        return tuple(path)

    def query_trials(
        self,
        *,
        phase: str | None = None,
        split: str | None = None,
        status: TrialStatus | None = None,
    ) -> tuple[TrialNode, ...]:
        """Filter trials in insertion order by optional phase, split, and status."""
        results: list[TrialNode] = []
        for tid in self._trial_order:
            node = self._trials[tid]
            if phase is not None and node.phase != phase:
                continue
            if split is not None and node.split != split:
                continue
            if status is not None and node.status is not status:
                continue
            results.append(node)
        return tuple(results)

    def set_incumbent(self, trial_id: str, *, phase: str | None = None) -> None:
        """Promote *trial_id* to incumbent, failing closed on missing or incomparable trials."""
        trial = self._trials.get(trial_id)
        if trial is None:
            raise ValueError(f"cannot set unknown trial {trial_id!r} as incumbent")
        if is_incomparable(trial):
            raise ValueError(f"cannot set incomparable trial {trial_id!r} as incumbent")
        if trial.status is not TrialStatus.OK:
            raise ValueError(f"cannot set non-ok trial {trial_id!r} ({trial.status.value}) as incumbent")
        self.incumbent_id = trial_id
        if phase:
            self.phase_incumbents[phase] = trial_id
        self.updated_at = timeutil.utcnow()

    def fold_context(
        self,
        *,
        max_trials: int = 12,
        max_evidence: int = 20,
        kinds: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Build a compact structured snapshot for Policy decision-making."""
        inc = self.get_trial(self.incumbent_id)
        recent = [self._trials[tid] for tid in self._trial_order[-max_trials:]]
        return {
            "run_id": self.run_id,
            "program_name": self.program_name,
            "phase": self.phase,
            "cycle": self.cycle,
            "incumbent": (
                {"trial_id": inc.trial_id, "config": inc.config, "metrics": inc.metrics}
                if inc is not None
                else None
            ),
            "elites": dict(self.archive.elites),
            "recent_trials": [
                {
                    "trial_id": t.trial_id,
                    "phase": t.phase,
                    "split": t.split,
                    "status": t.status.value,
                    "metrics": t.metrics,
                    "config": t.config,
                }
                for t in recent
            ],
            "evidence": self.evidence.fold_context(max_items=max_evidence, kinds=kinds),
            "steering_notes": list(self.steering_notes),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize full WorldState to a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "program_name": self.program_name,
            "baseline_id": self.baseline_id,
            "incumbent_id": self.incumbent_id,
            "phase_incumbents": dict(self.phase_incumbents),
            "completed_phases": list(self.completed_phases),
            "phase_cycles_used": dict(self.phase_cycles_used),
            "pipelines": {pid: _sanitize_json_value(doc) for pid, doc in self.pipelines.items()},
            "steering_notes": list(self.steering_notes),
            "cycle": self.cycle,
            "phase": self.phase,
            "degraded_streak": self.degraded_streak,
            "degraded_total": self.degraded_total,
            "updated_at": self.updated_at,
            "archive": self.archive.to_dict(),
            "evidence": self.evidence.to_dict(),
            "trials": [_trial_to_dict(self._trials[tid]) for tid in self._trial_order],
        }

    def _validate_promoted_trial(self, trial_id: str, label: str) -> None:
        trial = self._trials.get(trial_id)
        if trial is None:
            raise ValueError(f"checkpoint {label} references unknown trial {trial_id!r}")
        if is_incomparable(trial) or trial.status is not TrialStatus.OK:
            raise ValueError(f"checkpoint {label} references incomparable or non-ok trial {trial_id!r}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorldState:
        """Reconstruct a WorldState from a checkpoint dictionary, failing closed on tampering."""
        state = cls(run_id=str(data["run_id"]), program_name=str(data["program_name"]))
        state.completed_phases = [str(p) for p in (data.get("completed_phases") or ())]
        state.phase_cycles_used = {str(k): int(v) for k, v in (data.get("phase_cycles_used") or {}).items()}
        state.pipelines = _parse_checkpoint_pipelines(data.get("pipelines"))
        state.steering_notes = [str(n) for n in (data.get("steering_notes") or ())]
        state.cycle = int(data.get("cycle", 0))
        state.phase = str(data.get("phase") or "")
        state.degraded_streak = int(data.get("degraded_streak", 0))
        state.degraded_total = int(data.get("degraded_total", 0))
        state.updated_at = str(data.get("updated_at") or timeutil.utcnow())
        for raw_trial in data.get("trials") or ():
            state.add_trial(_trial_from_dict(raw_trial))
        base_id = data.get("baseline_id")
        if base_id is not None:
            base_str = str(base_id)
            if base_str not in state._trials:
                raise ValueError(f"checkpoint baseline_id references unknown trial {base_str!r}")
            state.baseline_id = base_str
        inc_id = data.get("incumbent_id")
        if inc_id is not None:
            state._validate_promoted_trial(str(inc_id), "incumbent_id")
            state.incumbent_id = str(inc_id)
        for ph, tid in (data.get("phase_incumbents") or {}).items():
            state._validate_promoted_trial(str(tid), f"phase_incumbents[{ph!r}]")
            state.phase_incumbents[str(ph)] = str(tid)
        state.archive = Archive.from_dict(data.get("archive") or {})
        for dim, tid in state.archive.elites.items():
            state._validate_promoted_trial(tid, f"archive.elites[{dim!r}]")
        state.evidence = EvidenceLedger.from_dict(list(data.get("evidence") or ()))
        return state

    def save_checkpoint(
        self,
        root: Path,
        rel: str = "checkpoint.json",
        *,
        anchor: str | Path | None = None,
    ) -> None:
        """Atomically persist WorldState beneath *root* as strict RFC-8259 JSON without following symlinks."""
        payload_text = (
            json.dumps(
                _sanitize_json_value(self.to_dict()),
                indent=2,
                sort_keys=True,
                ensure_ascii=True,
                allow_nan=False,
                default=str,
            )
            + "\n"
        )

        def _write() -> None:
            beneath_io.ensure_root_dir(root)
            beneath_io.write_text_atomic(root, rel, payload_text, mode=0o600, mkdir_parents=True, sync=True)

        beneath_io.call_with_anchor(anchor, _write)

    @classmethod
    def load_checkpoint(
        cls,
        root: Path,
        rel: str = "checkpoint.json",
        *,
        anchor: str | Path | None = None,
    ) -> WorldState:
        """Load WorldState beneath *root* using strict no-follow confined I/O."""
        # Probe via open_read (O_NOFOLLOW + RESOLVE_NO_SYMLINKS) so symlink leaves fail closed.
        raw_text = beneath_io.call_with_anchor(anchor, beneath_io.read_text, root, rel)
        def _reject_constant(token: str) -> Any:
            raise ValueError(f"checkpoint {rel!r} contains non-standard JSON constant {token!r}")

        parsed = json.loads(raw_text, parse_constant=_reject_constant)
        if not isinstance(parsed, dict):
            raise ValueError(f"checkpoint {rel!r} must contain a JSON object")
        return cls.from_dict(parsed)

    @staticmethod
    def checkpoint_exists(
        root: Path,
        rel: str = "checkpoint.json",
        *,
        anchor: str | Path | None = None,
    ) -> bool:
        """Check whether *rel* exists as a regular file strictly beneath *root*."""
        return bool(beneath_io.call_with_anchor(anchor, run_io.is_file_beneath, root, rel))
