/**
 * Shared test fixtures: an engine-3 joint run. Named `*.test.ts` so the i18n
 * drift check treats its Chinese sample notes as test data; the one test below
 * keeps the fixture itself consistent.
 */
import { describe, expect, it } from "vitest";
import type {
  ScratchEntry,
  SweepCycle,
  SweepResults,
  SweepStatus,
  Trial,
  TrialsView,
} from "@/lib/sweep-types";
import type { RunInputs } from "./run-view";

const paired = (gained: number, lost: number, p2: number, pg: number, pl: number) => ({
  ref: "",
  gained,
  lost,
  delta: gained - lost,
  z: 1,
  p_two_sided: p2,
  p_gain: pg,
  p_loss: pl,
});

export function jointTrials(): Trial[] {
  const base: Trial = {
    trial_id: "t-base", cycle_id: 0, config: { topfd: {}, toppic: {} }, split: "A",
    status: "ok", pfm: 30, role: "baseline", cached: { topfd: false },
  };
  const t1: Trial = {
    trial_id: "t-1", cycle_id: 1, config: { topfd: {}, toppic: { num_shift: 2 } }, split: "A",
    status: "ok", pfm: 38, role: "explore", block: "toppic", parent_id: "t-base",
    cached: { topfd: true }, source: "llm", paired: { ...paired(10, 2, 0.04, 0.02, 0.99), ref: "t-base" },
    effective_fdr: 0.0094, decoy_hits: 3, cost_seconds: { toppic: 300 },
  };
  const t2: Trial = {
    trial_id: "t-2", cycle_id: 1, config: { topfd: {}, toppic: { num_shift: 2, mass_error_tolerance: 5 } },
    split: "A", status: "ok", pfm: 37, role: "exploit", block: "toppic", parent_id: "t-1",
    cached: { topfd: true }, paired: { ...paired(1, 2, 1, 0.8, 0.5), ref: "t-1" },
  };
  const t3: Trial = {
    trial_id: "t-3", cycle_id: 2, config: { topfd: { max_charge: 40 }, toppic: { num_shift: 2 } },
    split: "A", status: "ok", pfm: 45, role: "explore", block: "topfd", parent_id: "t-1",
    cached: { topfd: false }, paired: { ...paired(9, 2, 0.07, 0.04, 0.99), ref: "t-1" },
  };
  const t4: Trial = {
    trial_id: "t-4", cycle_id: 3, config: { topfd: { max_charge: 40, ms_one_sn_ratio: 1 }, toppic: { num_shift: 2 } },
    split: "A", status: "ok", pfm: 50, role: "explore", block: "topfd", parent_id: "t-3",
    cached: { topfd: false }, note: "suspect: isotope-shift share 0.04 → 0.12",
    paired: { ...paired(8, 3, 0.2, 0.11, 0.97), ref: "t-3" },
  };
  return [base, t1, t2, t3, t4];
}

export function jointStatus(over: Partial<SweepStatus> = {}): SweepStatus {
  return {
    run_id: "as-joint", state: "RUNNING", interrupt_reason: null,
    created_at: "2026-10-02T06:00:00Z", started_at: "2026-10-02T06:00:10Z", finished_at: null,
    comparability_uncertain: false, cycles_total: 4, cycles_completed: 3, latest_cycle_id: 4,
    latest_cycle_status: "ok", best_proteoform_pass_count: 45, trajectory_proteoform_pass_count: [],
    outputs_dir: "/x", log_path: "/x/runner.log",
    mode: "joint", validation: "holdout", goal: { metric: "proteoform_pass_count", op: ">=", value: 60 },
    budget: { max_cpu_hours: 24, max_wall_clock_hours: 12, max_cycles: 20 }, engine: 3,
    cpu_hours_used: 3.4, baseline_id: "t-base", incumbent_id: "t-3", baseline_pfm: 30,
    scheduler: {
      order: ["toppic", "topfd"], block: "topfd", cycles: 1, stall: 1, exhausted: [],
      log: [{ cycle: 1, event: "end toppic visit (improved) → topfd" }],
    },
    ...over,
  };
}

export function cycles(n: number, inProgress = true): SweepCycle[] {
  return Array.from({ length: n }, (_, i) => ({
    run_id: "as-joint", cycle_id: i + 1, started_at: `2026-10-02T0${6 + i}:00:00Z`,
    finished_at: inProgress && i === n - 1 ? null : `2026-10-02T0${6 + i}:30:00Z`,
    status: "ok", stage_outputs: {}, best_metric_value: null, notes: null,
  }));
}

export function scratch(): ScratchEntry[] {
  return [
    { entry_id: "e1", cycle_id: 1, tool: "toppic", section: "high_leverage", content: "num_shift 1→2 有效\n\n_evidence: t-1_", body: "num_shift 1→2 有效", evidence: "t-1" },
    { entry_id: "e2", cycle_id: 3, tool: "topfd", section: "pitfalls", content: "ms_one_sn_ratio 1 引入同位素错配" },
    { entry_id: "e3", cycle_id: 1, tool: "toppic", section: "not_a_lever", content: "mass_error_tolerance 5 无效" },
  ];
}

export function trialsView(): TrialsView {
  return { trials: jointTrials(), effects: [], evidence: {}, selection_split: "A" };
}

export function inputs(over: Partial<RunInputs> = {}): RunInputs {
  return {
    status: jointStatus(),
    cycles: cycles(4),
    trials: trialsView(),
    hypotheses: [],
    scratch: scratch(),
    results: null,
    steering: [],
    ...over,
  };
}

export function finishedResults(decision: "tuned" | "default" = "tuned"): SweepResults {
  return {
    run_id: "as-joint", stop_reason: "converged", cycles: 6,
    best_metric_values: { proteoform_pass_count: 45 }, best_params: {},
    best_config: { topfd: { max_charge: 40 }, toppic: { num_shift: 2 } },
    adopted_config: decision === "tuned" ? { topfd: { max_charge: 40 }, toppic: { num_shift: 2 } } : { topfd: {}, toppic: {} },
    verification: {
      decision, validation: "holdout", baseline_selection: 30, incumbent_selection: 45,
      baseline_heldout: 31, incumbent_heldout: decision === "tuned" ? 42 : 30,
      heldout_paired: decision === "tuned"
        ? { gained: 13, lost: 2, z: 2.8, p_gain: 0.004, p_loss: 0.99, p_two_sided: 0.008 }
        : { gained: 3, lost: 4, z: -0.3, p_gain: 0.77, p_loss: 0.5, p_two_sided: 1 },
      reason: decision === "tuned" ? "incumbent beat the baseline" : "incumbent won on the selection half but not on the held-out half (selection bias)",
      final_full_pfm: decision === "tuned" ? 84 : 61,
    },
    mode: "joint", n_trials: 14, diagnostic_metrics_best: {},
    final: { pfm: decision === "tuned" ? 84 : 61, status: "ok", split: "full", trial_id: "t-f", config: {}, diagnostics: { effective_fdr: 0.0098, decoy_hits: 6 } },
  };
}

describe("fixtures", () => {
  it("every parent of a trial exists in the ledger", () => {
    const ids = new Set(jointTrials().map((t) => t.trial_id));
    for (const t of jointTrials()) if (t.parent_id) expect(ids.has(t.parent_id)).toBe(true);
  });
});
