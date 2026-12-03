"use client";

/** Formatting helpers shared by the run page (durations, stop reasons). */
import { useAutosearchT, type AutosearchKey } from "@/i18n/autosearch";

export function hoursBetween(start: string | null, end: string | null, now = Date.now()): number | null {
  if (!start) return null;
  const s = Date.parse(start);
  const e = end ? Date.parse(end) : now;
  if (Number.isNaN(s) || Number.isNaN(e)) return null;
  return Math.max(0, (e - s) / 3_600_000);
}

export function useDuration() {
  const as = useAutosearchT();
  return (hours: number | null): string => {
    if (hours == null) return "—";
    const min = Math.round(hours * 60);
    if (min < 60) return as("as.dur.min", { m: min });
    return as("as.dur.hm", { h: Math.floor(min / 60), m: `${min % 60}`.padStart(2, "0") });
  };
}

const STOP_KEYS = new Set([
  "goal_met", "budget_exhausted", "wall_clock_hit", "cycle_cap_hit", "hard_wall_hit",
  "degraded_limit", "user_requested", "depth_gate", "baseline_failed", "converged", "finish_requested",
  "goal_reached", "max_cycles", "time_budget_reached", "plateau_no_improvement", "completed", "aborted",
]);

export function stopLabel(as: ReturnType<typeof useAutosearchT>, reason: string): string {
  return STOP_KEYS.has(reason) ? as(`as.stop.${reason}` as AutosearchKey) : reason.replace(/_/g, " ");
}
