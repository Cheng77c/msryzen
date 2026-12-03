/**
 * Pure derivations behind the run status band: how far the run is overall,
 * how the best configuration compares with the default one, and which trial
 * is running. No React, so each rule is testable on its own.
 */
import type { SweepStatus, TrialsView } from "@/lib/sweep-types";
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
  base: number | null;
  best: number | null;
  delta: number | null;
  /** relative gain over the default, in percent */
  pct: number | null;
  /** strictly above the default */
  better: boolean;
  /** knob values that differ from the default, as "tool.param = value" */
  changes: string[];
}

export function bestComparison(status: SweepStatus, trials: TrialsView | null): BestComparison | null {
  const base = status.baseline_pfm ?? null;
  const best = status.best_proteoform_pass_count ?? null;
  if (base == null && best == null) return null;
  const delta = base != null && best != null ? best - base : null;
  const pct = delta != null && base ? (delta / base) * 100 : null;
  const byId = new Map((trials?.trials ?? []).map((t) => [t.trial_id, t]));
  const inc = status.incumbent_id ? byId.get(status.incumbent_id) : undefined;
  const ref = status.baseline_id ? byId.get(status.baseline_id) : undefined;
  const changes =
    inc && ref && inc.trial_id !== ref.trial_id
      ? diffConfig(inc.config, ref.config).map((c) => `${c.tool}.${c.param} = ${fmtValue(c.to) ?? "—"}`)
      : [];
  return { base, best, delta, pct, better: delta != null && delta > 0, changes };
}

/** The trial the run is on: the k+1-th chosen one when k have finished. */
export function runningTrial(progress: NonNullable<SweepStatus["cycle_progress"]>): string | null {
  if (progress.stage_current !== "execute") return null;
  const changes = progress.trial_changes[progress.trials_done];
  if (!changes) return null;
  const parts = Object.entries(changes).map(([k, v]) => `${k} = ${fmtValue(v) ?? "—"}`);
  return parts.length ? parts.join(", ") : null;
}
