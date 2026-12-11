/**
 * Sweep runner types — mirror the FastAPI router shapes in
 * topdown_agent/api/sweeps.py and SweepManager dataclasses.
 *
 * Hand-maintained: kept minimal because the existing sync-schemas script
 * does not cover the sweep tables yet.
 */

export type SweepState =
  | "CREATED"
  | "RUNNING"
  | "PAUSED"
  | "AWAITING_APPROVAL"
  | "FALLBACK_TAKEN"
  | "INTERRUPTED"
  | "COMPLETED"
  | "ABORTED";

export type CycleStatus = "ok" | "degraded" | "aborted";

export type ScratchSection = "high_leverage" | "pitfalls" | "not_a_lever";

export type SweepObjective = "balanced" | "depth" | "annotation" | (string & {});

export type AdoptedBy = "depth" | "annotation" | (string & {});

export interface PhaseSpec {
  phase_id: string;
  program_name: string;
  budget_weight: number;
  required_capabilities: string[];
  objective: string;
  description: string;
}

export interface ProgramMetadata {
  name: string;
  title: string;
  description: string;
  required_capabilities?: string[];
  required_families?: string[];
  supported_objectives: string[];
  supported_actions: string[];
  metric_dimensions: string[];
  phase_names: string[];
  phases: PhaseSpec[];
  version?: string;
}

export interface EvidenceRecord {
  evidence_id: string;
  kind: string;
  source_trial_id: string;
  payload: Record<string, unknown>;
  confidence: number;
  artifact_rel: string;
}

export interface HarnessJudgeVerdict {
  kind: "screened" | "adopted" | "rejected" | "incomparable" | (string & {});
  adopted_by?: string | null;
  stats?: Record<string, unknown>;
  reason?: string;
}

export interface HarnessTrialNode {
  trial_id: string;
  parent_id: string | null;
  phase: string;
  cycle: number;
  split: string;
  action: Record<string, unknown>;
  config: ToolConfig;
  metrics: Record<string, number>;
  artifacts: Record<string, string>;
  verdict?: HarnessJudgeVerdict | null;
  status: string;
  elapsed_s?: number;
  error?: string | null;
  paired_keys?: Record<string, string[]>;
  pipeline_id?: string;
  inputs?: string[];
  authorized_file_params?: Record<string, string[]>;
}

export interface HarnessArchive {
  elites: Record<string, string>;
  scores: Record<string, number>;
  higher_is_better?: Record<string, boolean>;
}

export interface WorldStateSnapshot {
  run_id: string;
  program_name: string;
  harness?: "v2";
  program_metadata?: ProgramMetadata | null;
  baseline_id?: string | null;
  incumbent_id: string | null;
  phase_incumbents?: Record<string, string>;
  phase: string;
  completed_phases: string[];
  phase_cycles_used?: Record<string, number>;
  cycle?: number;
  degraded_streak?: number;
  degraded_total?: number;
  updated_at?: string;
  evidence_count?: number;
  archive: HarnessArchive;
  trials: HarnessTrialNode[];
  evidence: EvidenceRecord[];
}

export interface HarnessEvidenceResponse {
  run_id: string;
  program_name?: string | null;
  kind_filter?: string | null;
  total: number;
  counts_by_kind: Record<string, number>;
  records: EvidenceRecord[];
}

export interface SweepRun {
  run_id: string;
  thread_id?: string | null;
  state: SweepState;
  queued?: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  /** list summary (absent on old backends) */
  mode?: SweepMode | null;
  objective?: SweepObjective | null;
  cycles?: number;
  best_pfm?: number | null;
  baseline_pfm?: number | null;
  decision?: SweepVerification["decision"] | null;
  final_pfm?: number | null;
  low_depth_exploratory?: boolean;
  stop_reason?: string | null;
  harness?: "v1" | "v2" | null;
  program_name?: string | null;
  program_metadata?: ProgramMetadata | null;
  phase?: string | null;
  completed_phases?: string[];
  elites?: Record<string, string>;
  evidence_count?: number;
}

export interface SweepStatus {
  run_id: string;
  state: SweepState;
  queued?: boolean;
  interrupt_reason: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  heartbeat_at?: string | null;
  stage_diagnostics?: {
    recent?: Array<{ stage?: string; tool?: string; status?: string }>;
  } | null;
  comparability_uncertain: boolean;
  cycles_total: number;
  cycles_completed: number;
  latest_cycle_id: number | null;
  latest_cycle_status: CycleStatus | null;
  best_proteoform_pass_count: number | null;
  trajectory_proteoform_pass_count: number[];
  outputs_dir: string;
  log_path: string;
  // ── overview (absent on older backends / runs) ──
  mode?: SweepMode | null;
  objective?: SweepObjective | null;
  validation?: "holdout" | "none" | null;
  goal?: { metric: string; op: string; value: number } | null;
  budget?: {
    max_cpu_hours?: number | null;
    max_wall_clock_hours?: number | null;
    max_cycles?: number | null;
  } | null;
  /** 3 = trial ledger engine; 0/undefined = legacy */
  engine?: number | null;
  cpu_hours_used?: number | null;
  scheduler?: SchedulerSnapshot | null;
  baseline_id?: string | null;
  incumbent_id?: string | null;
  baseline_pfm?: number | null;
  baseline_named_ptm?: number | null;
  incumbent_named_ptm?: number | null;
  adopted_by?: AdoptedBy | null;
  heldout_paired?: PairedComparison | null;
  heldout_annotation_paired?: PairedComparison | null;
  depth_gate_tripped?: boolean;
  stop_reason?: string | null;
  decision?: SweepVerification["decision"] | null;
  final_pfm?: number | null;
  low_depth_exploratory?: boolean;
  /** hours worked against the wall-clock budget, as of the last finished round */
  wall_clock?: { used_hours: number; max_hours: number; remaining_hours?: number } | null;
  /** where a RUNNING run stands inside its current round; absent on older backends */
  cycle_progress?: CycleProgress | null;
  harness?: "v1" | "v2" | null;
  program_name?: string | null;
  program_metadata?: ProgramMetadata | null;
  phase?: string | null;
  completed_phases?: string[];
  elites?: Record<string, string>;
  evidence_count?: number;
}

export interface CycleProgress {
  phase: "baseline" | "cycle" | "between" | "wrapup";
  cycle_id: number | null;
  /** stage names of a round, in order */
  stages: string[];
  stages_done: string[];
  stage_current: string | null;
  stage_since: string | null;
  block: string | null;
  trials_planned: number | null;
  trials_done: number;
  /** knob changes of the trials chosen for this round, in run order */
  trial_changes: Record<string, unknown>[];
}

/** Block-coordinate schedule of a joint run (scheduler.py). */
export interface SchedulerSnapshot {
  order: string[];
  /** tool whose knobs the current cycle may change */
  block: string | null;
  /** cycles spent in this visit */
  cycles: number;
  /** cycles in this visit without a new incumbent */
  stall: number;
  exhausted: string[];
  improved_in_visit?: boolean;
  log: { cycle: number; event: string }[];
}

export type ToolConfig = Record<string, Record<string, unknown>>;

/** Paired comparison against the parent configuration on the same spectra. */
export interface PairedComparison {
  ref?: string;
  gained?: number;
  lost?: number;
  delta?: number;
  z?: number;
  p_gain?: number;
  p_loss?: number;
  p_two_sided?: number;
}

/** One scored configuration (trials.Trial). */
export interface Trial {
  trial_id: string;
  cycle_id: number;
  config: ToolConfig;
  split: string;
  status: string;
  pfm: number | null;
  ptm_masses_recovered?: number | null;
  named_ptm_count?: number | null;
  unknown_shift_count?: number | null;
  incumbent?: boolean;
  pfm_std?: number;
  decoy_hits?: number | null;
  effective_fdr?: number | null;
  diagnostics?: Record<string, number>;
  cost_seconds?: Record<string, number>;
  cached?: Record<string, boolean>;
  role: string;
  source?: string;
  block?: string | null;
  parent_id?: string | null;
  hypothesis_id?: string | null;
  note?: string;
  artifact?: Record<string, string>;
  paired?: PairedComparison;
  phase?: string;
  cycle?: number;
  metrics?: Record<string, number>;
  verdict?: HarnessJudgeVerdict | null;
}

export interface KnobEffectObservation {
  from: unknown;
  to: unknown;
  delta: number;
  background: string;
  p: number | null;
  resolved: boolean;
  gained: number | null;
  lost: number | null;
}

export interface KnobEffect {
  knob: string;
  observations: KnobEffectObservation[];
  interaction: boolean;
}

export interface TrialsView {
  trials: Trial[];
  effects: KnobEffect[];
  evidence: {
    shift_evidence?: string | null;
    ptm_candidates?: unknown;
    mass_error?: Record<string, unknown> | null;
    records?: EvidenceRecord[];
    by_kind?: Record<string, number>;
  };
  selection_split?: string;
  harness?: "v1" | "v2" | null;
  program_name?: string | null;
  program_metadata?: ProgramMetadata | null;
  phase?: string | null;
  completed_phases?: string[];
  elites?: Record<string, string>;
  evidence_count?: number;
}

export interface SteeringEntry {
  ts: string | null;
  directive: string;
}

export interface SweepCycle {
  run_id: string;
  cycle_id: number;
  started_at: string;
  finished_at: string | null;
  status: CycleStatus;
  stage_outputs: Record<string, unknown>;
  best_metric_value: number | null;
  notes: string | null;
}

/** Reasoning UI: one row of cycle_stage_outputs (migration 005). */
export interface CycleStageOutput {
  run_id: string;
  cycle_id: number;
  stage_order: number;
  stage_name:
    | "gap"
    | "hypothesize"
    | "design"
    | "acquire"
    | "execute"
    | "reflect"
    | string;
  summary: string | null;
  metadata: Record<string, unknown>;
  fallback_used: boolean;
  fallback_reason: string | null;
  fallback_from: string | null;
  emitted_at: string;
}

export type Verdict =
  | "provisional_confirmed"
  | "confirmed"
  | "provisional_refuted"
  | "refuted"
  | "noisy"
  | "inconclusive"
  | string;

/** One verdict observation for a hypothesis (one Reflect cycle). */
export interface HypothesisVerdict {
  cycle_id: number;
  verdict: Verdict;
  effect_size_pct: number | null;
}

/** Reasoning UI row: a hypothesis + its verdict trail across cycles. */
export interface HypothesisRow {
  hypothesis_id: string;
  first_seen_cycle: number;
  first_seen_at: string;
  knob: string;
  claim: string;
  mechanism: string;
  expected_direction: "up" | "down" | string;
  expected_pct: number;
  falsifier: string;
  confidence: number;
  verdicts: HypothesisVerdict[];
}

export interface ScratchEntry {
  entry_id: string;
  cycle_id: number;
  tool: string;
  section: ScratchSection;
  content: string;
  /** note without its trailing evidence line */
  body?: string;
  evidence?: string;
}

export type SweepMode = string;

export interface StartSweepBody {
  /** What to tune; omitted → inferred (msalign → search only, mzML alone → joint). */
  mode?: SweepMode | null;
  objective?: SweepObjective | null;
  program?: string | null;
  harness?: "v1" | "v2" | null;
  pipeline?: Record<string, unknown> | null;
  variant_table_path?: string | null;
  /** holdout (default): select on half the spectra, adopt only if the other half agrees. */
  validation?: "holdout" | "none" | null;
  /** .msalign for search-only mode; deconvolution/joint modes deconvolute the mzML themselves. */
  dataset_path?: string | null;
  fasta_path: string;
  feature_path?: string | null;
  /** raw mzML for deconvolution/joint modes. */
  mzml_path?: string | null;
  goal_value?: number | null;
  goal_metric?: string;
  goal_op?: ">=" | ">" | "==";
  max_cpu_hours?: number;
  max_wall_clock_hours?: number;
  max_disk_gb?: number;
  max_cycles?: number | null;
  /** >1 → extra searches on spectrum subsamples for a noise band; the score stays the whole-input count. */
  confirmation_runs?: number;
  run_id?: string | null;
  /** chat thread that owns the run; scopes files + listing to its workspace. */
  thread_id?: string | null;
  /** pinned for every trial, never tuned, keyed by tool id. */
  fixed_params?: Record<string, Record<string, unknown>> | null;
  /** minimum baseline count on the selection split before tuning. */
  depth_gate?: number | null;
  /** hybrid (default): model + classical proposer; classic: no model (control arm). */
  proposer?: "hybrid" | "classic" | null;
  /** A/B split salt; runs sharing it split identically. Omitted → the run id. */
  split_salt?: string | null;
}

export interface StartSweepResult {
  run_id: string;
  pid: number;
  outputs_dir: string;
}

/** Terminal results (P5). null until the run finalizes. */
export interface SweepResults {
  run_id: string;
  stop_reason: string;
  cycles: number;
  best_metric_values: Record<string, number>;
  /** flat view of the incumbent: search knobs by name, deconvolution knobs prefixed by tool id. */
  best_params: Record<string, unknown>;
  /** the incumbent per tool id (selection-split winner). */
  best_config?: Record<string, Record<string, unknown>>;
  /** what the run adopts after held-out verification (may be the defaults). */
  adopted_config?: Record<string, Record<string, unknown>> | null;
  verification?: SweepVerification | null;
  mode?: SweepMode;
  objective?: SweepObjective | null;
  n_trials?: number;
  /** diagnostics of the best-scoring search (coherent with best_params). */
  diagnostic_metrics_best: Record<string, number>;
  /** the run's result: the adopted configuration searched on all spectra. */
  final?: SweepFinal | null;
  /** The backend's verdict on issuing this run as a preset; the UI never re-derives it. */
  preset_eligible?: boolean | null;
  /** Why the backend refuses, when `preset_eligible` is false. */
  preset_ineligible_reason?: string | null;
  harness?: "v1" | "v2" | null;
  program_name?: string | null;
  program_metadata?: ProgramMetadata | null;
  phase?: string | null;
  completed_phases?: string[];
  elites?: Record<string, string>;
  evidence_count?: number;
}

/** results.json `final`: the adopted configuration's full-data search. */
export interface SweepFinal {
  /** proteoforms @ 1% FDR; null when that search failed. */
  pfm: number | null;
  status: string;
  split: string;
  trial_id: string;
  config: Record<string, Record<string, unknown>>;
  decision?: SweepVerification["decision"] | null;
  diagnostics: Record<string, number>;
  work_dir?: string;
}

/** Held-out check of the selection-split winner (results.json `verification`). */
export interface SweepVerification {
  decision: "tuned" | "default" | "error" | "none";
  objective?: SweepObjective | null;
  adopted_by?: AdoptedBy | null;
  adopt_annotation_p?: number | null;
  reason?: string;
  validation?: "holdout" | "none";
  low_depth_exploratory?: boolean;
  baseline_selection?: number | null;
  incumbent_selection?: number | null;
  baseline_selection_named_ptm?: number | null;
  incumbent_selection_named_ptm?: number | null;
  baseline_heldout?: number | null;
  incumbent_heldout?: number | null;
  baseline_heldout_named_ptm?: number | null;
  incumbent_heldout_named_ptm?: number | null;
  heldout_gain?: number | null;
  /** paired comparison on the held-out half: identifications gained/lost,
   * exact one-sided McNemar p for a gain / a loss, two-sided p. */
  heldout_paired?: {
    gained: number;
    lost: number;
    delta?: number;
    z: number;
    p_gain?: number;
    p_loss?: number;
    p_two_sided?: number;
  } | null;
  heldout_annotation_paired?: PairedComparison | null;
  /** exact two-sided p ≤ 0.05 — the held-out difference is resolved. */
  heldout_resolvable?: boolean | null;
  /** the adoption gate: one-sided exact p on the held-out half. */
  adopt_p?: number | null;
  /** the held-out gain came with a rise in isotope-shifted identifications. */
  suspect?: boolean | null;
  final_full_pfm?: number | null;
}

/** Open-search discovery (FR-6). null until the run finalizes. */
export interface CandidateModifications {
  /** known PTM name → support count */
  recovered: Record<string, number>;
  /** [mass-shift Da, support count] for masses matching no known PTM */
  candidate_modifications: [number, number][];
}

export interface SteeringResult {
  run_id: string;
  directive: string;
  status: string;
}
