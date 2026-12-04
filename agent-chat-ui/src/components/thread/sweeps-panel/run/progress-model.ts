/**
 * Pure derivations behind the run status band: how far the run is overall,
 * how the best configuration compares with the default one, and which trial
 * is running. No React, so each rule is testable on its own.
 */
import type {
  AdoptedBy,
  PairedComparison,
  SweepObjective,
  SweepResults,
  SweepStatus,
  Trial,
  TrialsView,
} from "@/lib/sweep-types";
import { diffConfig, fmtValue } from "./run-view";

/** Without a heartbeat for this long a RUNNING run is shown as possibly stopped. */
export const STOPPED_AFTER_MS = 2 * 60_000;

export type Tone = "run" | "done" | "bad" | "warn" | "idle";

export function toneOf(status: SweepStatus, stopped: boolean): Tone {
  switch (status.state) {
    case "RUNNING":
      return stopped ? "warn" : "run";
    case "COMPLETED":
      return "done";
    case "INTERRUPTED":
    case "ABORTED":
      return "bad";
    case "PAUSED":
    case "AWAITING_APPROVAL":
    case "FALLBACK_TAKEN":
      return "warn";
    default:
      return "idle";
  }
}

export function heartbeatAge(status: SweepStatus, now: number): number | null {
  const at = status.heartbeat_at ? Date.parse(status.heartbeat_at) : NaN;
  return Number.isFinite(at) ? Math.max(0, now - at) : null;
}

export interface Overall {
  /** which wording to use */
  kind: "baseline" | "roundOf" | "round" | "done";
  n: number;
  max: number | null;
  /** 0–100, null when the run has no measurable total */
  pct: number | null;
  /** wall-clock budget line, when progress is measured by it */
  budget: { used: number; max: number } | null;
}

const clampPct = (v: number) => Math.max(0, Math.min(100, Math.round(v)));

export function overallProgress(status: SweepStatus): Overall {
  const finished = status.cycles_completed;
  const open = status.state === "RUNNING" && status.cycles_total > finished;
  const n = open ? (status.latest_cycle_id ?? finished + 1) : finished;
  const max = status.budget?.max_cycles ?? null;
  const wall = status.wall_clock ?? null;
  const wallMax = wall?.max_hours ?? status.budget?.max_wall_clock_hours ?? null;

  if (status.state === "COMPLETED") {
    return { kind: "done", n: finished, max, pct: 100, budget: null };
  }
  if (n === 0 && status.state === "RUNNING") {
    return { kind: "baseline", n: 0, max, pct: 0, budget: null };
  }
  if (max) {
    return { kind: "roundOf", n: Math.min(n, max), max, pct: clampPct((finished / max) * 100), budget: null };
  }
  if (wall && wallMax) {
    return {
      kind: "round", n, max: null, pct: null,
      budget: { used: wall.used_hours, max: wallMax },
    };
  }
  return { kind: "round", n, max: null, pct: null, budget: null };
}

export interface BestComparison {
  objective: SweepObjective;
  base: number | null;
  best: number | null;
  delta: number | null;
  /** relative gain over the default, in percent */
  pct: number | null;
  /** strictly above the default */
  better: boolean;
  namedBase: number | null;
  namedBest: number | null;
  namedDelta: number | null;
  namedBetter: boolean;
  adoptedBy: AdoptedBy | null;
  heldoutPaired: PairedComparison | null;
  heldoutAnnotationPaired: PairedComparison | null;
  /** knob values that differ from the default, as "tool.param = value" */
  changes: string[];
}

const trialNamedPtm = (t: Trial | undefined): number | null => {
  if (!t) return null;
  if (t.named_ptm_count != null) return t.named_ptm_count;
  const diag = t.diagnostics?.named_ptm_proteoform_count;
  return diag != null ? diag : null;
};

export function bestComparison(
  status: SweepStatus,
  trials: TrialsView | null,
  results: SweepResults | null = null,
): BestComparison | null {
  const base = status.baseline_pfm ?? null;
  const best = status.best_proteoform_pass_count ?? null;
  if (base == null && best == null) return null;
  const delta = base != null && best != null ? best - base : null;
  const pct = delta != null && base ? (delta / base) * 100 : null;
  const byId = new Map((trials?.trials ?? []).map((t) => [t.trial_id, t]));
  const inc = status.incumbent_id ? byId.get(status.incumbent_id) : undefined;
  const ref = status.baseline_id ? byId.get(status.baseline_id) : undefined;
  const ver = results?.verification ?? null;
  const objective: SweepObjective = status.objective ?? results?.objective ?? ver?.objective ?? "balanced";
  const namedBase = status.baseline_named_ptm ?? ver?.baseline_selection_named_ptm ?? trialNamedPtm(ref);
  const namedBest = status.incumbent_named_ptm ?? ver?.incumbent_selection_named_ptm ?? trialNamedPtm(inc);
  const namedDelta = namedBase != null && namedBest != null ? namedBest - namedBase : null;
  const adoptedBy = status.adopted_by ?? ver?.adopted_by ?? null;
  const heldoutPaired = status.heldout_paired ?? ver?.heldout_paired ?? null;
  const heldoutAnnotationPaired = status.heldout_annotation_paired ?? ver?.heldout_annotation_paired ?? null;
  const changes =
    inc && ref && inc.trial_id !== ref.trial_id
      ? diffConfig(inc.config, ref.config).map((c) => `${c.tool}.${c.param} = ${fmtValue(c.to) ?? "—"}`)
      : [];
  return {
    objective,
    base,
    best,
    delta,
    pct,
    better: delta != null && delta > 0,
    namedBase,
    namedBest,
    namedDelta,
    namedBetter: namedDelta != null && namedDelta > 0,
    adoptedBy,
    heldoutPaired,
    heldoutAnnotationPaired,
    changes,
  };
}

/** The trial the run is on: the k+1-th chosen one when k have finished. */
export function runningTrial(progress: NonNullable<SweepStatus["cycle_progress"]>): string | null {
  if (progress.stage_current !== "execute") return null;
  const changes = progress.trial_changes[progress.trials_done];
  if (!changes) return null;
  const parts = Object.entries(changes).map(([k, v]) => `${k} = ${fmtValue(v) ?? "—"}`);
  return parts.length ? parts.join(", ") : null;
}
