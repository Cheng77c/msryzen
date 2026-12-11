/**
 * Pure view model for the AutoSearch run page.
 *
 * Every backend shape difference is absorbed here, so components only read a
 * `RunView`: engine 3 runs (trial ledger, A/B selection, joint deconv+search
 * schedule) and older runs (cycles + hypotheses only) render through the same
 * components. Rules that decide how a result is worded mirror the backend's:
 * reflect.compute_verdicts (verdict words), execute._replaces_incumbent
 * (the incumbent step line) and scheduler (block visit / switch rules).
 */
import type {
  HypothesisRow,
  PairedComparison,
  ScratchEntry,
  SchedulerSnapshot,
  SteeringEntry,
  SweepCycle,
  SweepObjective,
  SweepResults,
  SweepStatus,
  ToolConfig,
  Trial,
  TrialsView,
  WorldStateSnapshot,
} from "@/lib/sweep-types";
import { registryCache, type RegistrySnapshot } from "@/lib/tool-registry/registry";
import { compareToolPipelineOrder, resolveDeconvCacheState } from "@/lib/tool-registry/roles";
import { buildHarnessRowsForInput, isHarnessV2 } from "./harness-helpers";
import { replacesIncumbent, SUGGESTIVE_P } from "./objective-rules";

/** evidence.RESOLVED_P — exact two-sided McNemar p for a resolved difference. */
export const RESOLVED_P = 0.05;
export { SUGGESTIVE_P };
/** scheduler.PATIENCE / QUOTA. */
export const PATIENCE = 2;
export const QUOTA = 4;

export type TrialVerdict =
  | "baseline"
  | "resolved_gain"
  | "resolved_loss"
  | "suggestive_gain"
  | "suggestive_loss"
  | "noise"
  | "inert"
  | "suspect_gain"
  | "confounded"
  | "failed"
  | "no_change"
  | "no_reference";

export interface ParamChange {
  tool: string;
  param: string;
  /** undefined → the tool default */
  from: unknown;
  to: unknown;
}

export interface TrialRow {
  trialId: string;
  cycleId: number;
  role: string;
  source: string;
  block: string | null;
  pfm: number | null;
  parentPfm: number | null;
  /** pfm − parentPfm */
  delta: number | null;
  changes: ParamChange[];
  paired: PairedComparison | null;
  verdict: TrialVerdict;
  /** Deconvolution output reused from an identical earlier run */
  reusedTopfd: boolean;
  /** Deconvolution actually ran for this trial */
  ranTopfd: boolean;
  pfmStd: number;
  effectiveFdr: number | null;
  decoyHits: number | null;
  costSeconds: number;
  becameIncumbent: boolean;
  isIncumbent: boolean;
  note: string;
}

export type StreamEvent =
  | {
      kind: "cycle";
      key: string;
      cycleId: number;
      status: string;
      startedAt: string | null;
      finishedAt: string | null;
      inProgress: boolean;
      block: string | null;
      /** a trial of this round became the incumbent (legacy: the count rose) */
      improved: boolean;
      trials: TrialRow[];
      /** legacy runs: the hypothesis knob and verdict of this cycle */
      legacyKnob?: string;
      legacyVerdict?: string;
      legacyPfm?: number | null;
    }
  | { kind: "baseline"; key: string; trial: TrialRow }
  | { kind: "steer"; key: string; cycleId: number; ts: string | null; directive: string }
  | {
      kind: "schedule";
      key: string;
      cycleId: number;
      event:
        | { type: "switch"; from: string; outcome: "improved" | "fruitless"; to: string | null }
        | { type: "revive"; tool: string; after: string }
        | { type: "exhausted"; tool: string }
        | { type: "raw"; text: string };
    }
  | { kind: "outcome"; key: string; stopReason: string | null; decision: string | null };

export interface Headline {
  /** delta: running engine-3 (Δ vs baseline); final: full-data rerun; best: legacy */
  kind: "delta" | "final" | "best" | "none";
  value: number | null;
  baseline: number | null;
  best: number | null;
  final: number | null;
  decision: string | null;
  selectionHalf: boolean;
}

export interface Summary {
  state: SweepStatus["state"];
  mode: string | null;
  objective: SweepObjective;
  engine3: boolean;
  headline: Headline;
  goal: number | null;
  cycleNow: number;
  cycleMax: number | null;
  cpuUsed: number | null;
  cpuMax: number | null;
  wallStart: string | null;
  wallEnd: string | null;
  wallMax: number | null;
  block: {
    tool: string | null;
    cycleInVisit: number;
    stall: number;
    /** cycles left in this visit before the schedule moves on */
    leftBeforeSwitch: number;
    exhausted: string[];
    other: string | null;
  } | null;
  stopReason: string | null;
  lowDepthExploratory: boolean;
  trust: {
    fdrUncertain: boolean;
    suspectTrials: number;
    degradedStreak: number;
  };
}

export interface Finding {
  entryId: string;
  cycleId: number;
  tool: string;
  section: string;
  body: string;
  evidence: string;
}

export interface RunView {
  summary: Summary;
  events: StreamEvent[];
  trials: TrialRow[];
  findings: Finding[];
  steering: SteeringEntry[];
}

export interface RunInputs {
  status: SweepStatus;
  cycles: SweepCycle[] | null;
  trials: TrialsView | null;
  hypotheses: HypothesisRow[] | null;
  scratch: ScratchEntry[] | null;
  results: SweepResults | null;
  steering: SteeringEntry[] | null;
  worldState?: WorldStateSnapshot | null;
}

// ─────────────────────────────── trials ─────────────────────────────────────

const isObj = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

type RoleSnap = Pick<RegistrySnapshot, "byName" | "tools">;

/** Knobs that differ between two per-tool configurations ("_" keys ignored). */
export function diffConfig(
  next: ToolConfig,
  prev: ToolConfig | null,
  snap: RoleSnap = registryCache,
): ParamChange[] {
  const out: ParamChange[] = [];
  const tools = new Set([...Object.keys(next ?? {}), ...Object.keys(prev ?? {})]);
  for (const tool of [...tools].sort((a, b) => compareToolPipelineOrder(a, b, snap))) {
    const a = isObj(prev?.[tool]) ? (prev![tool] as Record<string, unknown>) : {};
    const b = isObj(next?.[tool]) ? (next[tool] as Record<string, unknown>) : {};
    const keys = new Set([...Object.keys(a), ...Object.keys(b)].filter((k) => !k.startsWith("_")));
    for (const p of [...keys].sort()) {
      if (!same(a[p], b[p])) out.push({ tool, param: p, from: a[p], to: b[p] });
    }
  }
  return out;
}

/** Deconvolution tools before search engines: the pipeline order. */
export const toolOrder = (a: string, b: string): number => compareToolPipelineOrder(a, b);

/** Mirror of reflect.compute_verdicts, from the ledger alone. */
export function trialVerdict(t: Trial, parent: Trial | null, changes: ParamChange[]): TrialVerdict {
  if (t.role === "baseline") return "baseline";
  if (t.status !== "ok") return "failed";
  if (!parent) return "no_reference";
  if (changes.length === 0) return "no_change";
  if (changes.length > 1) return "confounded";
  const note = t.note ?? "";
  if (note.includes("inert")) return "inert";
  if (note.includes("suspect")) return "suspect_gain";
  const p = t.paired;
  if (!p || p.ref == null) return "noise";
  const up = (p.delta ?? 0) > 0;
  if ((p.p_two_sided ?? 1) <= RESOLVED_P) return up ? "resolved_gain" : "resolved_loss";
  const pg = p.p_gain ?? 1;
  const pl = p.p_loss ?? 1;
  if (Math.min(pg, pl) <= SUGGESTIVE_P) return pg <= pl ? "suggestive_gain" : "suggestive_loss";
  return "noise";
}

export function buildTrialRows(
  view: TrialsView | null,
  incumbentId: string | null | undefined,
  objective: SweepObjective = "balanced",
  snap: RoleSnap = registryCache,
): TrialRow[] {
  const trials = view?.trials ?? [];
  const byId = new Map(trials.map((t) => [t.trial_id, t]));
  const sel = view?.selection_split ?? "A";
  const base = trials.find((t) => t.split === sel && t.role === "baseline") ?? null;
  let cur: Trial | null = null;
  return trials.map((t) => {
    const parent = t.parent_id ? byId.get(t.parent_id) ?? null : null;
    const changes = parent ? diffConfig(t.config, parent.config, snap) : [];
    let became = false;
    if (
      t.split === sel
      && t.role !== "verify"
      && t.role !== "final"
      && replacesIncumbent(t, cur, base, objective)
    ) {
      cur = t;
      became = true;
    }
    const cost = Object.values(t.cost_seconds ?? {}).reduce((s, v) => s + (v || 0), 0);
    const deconvCached = resolveDeconvCacheState(t.cached, snap);
    return {
      trialId: t.trial_id,
      cycleId: t.cycle_id,
      role: t.role,
      source: t.source ?? "",
      block: t.block ?? null,
      pfm: t.pfm,
      parentPfm: parent?.pfm ?? null,
      delta: t.pfm != null && parent?.pfm != null ? t.pfm - parent.pfm : null,
      changes,
      paired: t.paired && t.paired.ref != null ? t.paired : null,
      verdict: trialVerdict(t, parent, changes),
      reusedTopfd: deconvCached === true,
      ranTopfd: deconvCached === false,
      pfmStd: t.pfm_std ?? 0,
      effectiveFdr: t.effective_fdr ?? null,
      decoyHits: t.decoy_hits ?? null,
      costSeconds: cost,
      becameIncumbent: became,
      isIncumbent: t.trial_id === incumbentId,
      note: t.note ?? "",
    };
  });
}

// ─────────────────────────────── schedule ───────────────────────────────────

export function parseScheduleEvent(text: string): Extract<StreamEvent, { kind: "schedule" }>["event"] {
  let m = /^end (\w+) visit \((improved|fruitless)\) → (.+)$/.exec(text);
  if (m) {
    const to = m[3] === "all blocks exhausted" ? null : m[3];
    return { type: "switch", from: m[1], outcome: m[2] as "improved" | "fruitless", to };
  }
  m = /^revive (\w+) after (\w+) improved$/.exec(text);
  if (m) return { type: "revive", tool: m[1], after: m[2] };
  m = /^(\w+) exhausted/.exec(text);
  if (m) return { type: "exhausted", tool: m[1] };
  return { type: "raw", text };
}

function blockInfo(s: SchedulerSnapshot | null | undefined): Summary["block"] {
  if (!s || !s.block) return null;
  const left = Math.max(0, Math.min(PATIENCE - s.stall, QUOTA - s.cycles));
  const other = (s.order ?? []).find((t) => t !== s.block && !(s.exhausted ?? []).includes(t)) ?? null;
  return {
    tool: s.block,
    cycleInVisit: s.cycles + 1,
    stall: s.stall,
    leftBeforeSwitch: left,
    exhausted: s.exhausted ?? [],
    other,
  };
}

// ─────────────────────────────── summary ────────────────────────────────────

function degradedStreak(cycles: SweepCycle[]): number {
  let n = 0;
  for (let i = cycles.length - 1; i >= 0; i--) {
    if (cycles[i].status === "degraded") n++;
    else if (cycles[i].finished_at) break;
  }
  return n;
}

export function buildSummary(inp: RunInputs, rows: TrialRow[]): Summary {
  const st = inp.status;
  const r = inp.results;
  const engine3 = (st.engine ?? 0) >= 3 || rows.length > 0;
  const cycles = [...(inp.cycles ?? [])].sort((a, b) => a.cycle_id - b.cycle_id);
  const baseline = st.baseline_pfm ?? rows.find((t) => t.role === "baseline")?.pfm ?? null;
  const best = st.best_proteoform_pass_count ?? null;
  const final = r?.final?.pfm ?? st.final_pfm ?? null;
  const decision = r?.verification?.decision ?? st.decision ?? null;
  const selectionHalf = engine3 && (r?.verification?.validation ?? st.validation ?? "holdout") === "holdout";
  let headline: Headline;
  if (engine3 && final != null) {
    headline = { kind: "final", value: final, baseline, best, final, decision, selectionHalf };
  } else if (engine3 && baseline != null && best != null) {
    headline = { kind: "delta", value: best - baseline, baseline, best, final, decision, selectionHalf };
  } else if (best != null) {
    headline = { kind: "best", value: best, baseline, best, final, decision, selectionHalf };
  } else {
    headline = { kind: "none", value: null, baseline, best, final, decision, selectionHalf };
  }
  const terminal = st.state === "COMPLETED" || st.state === "ABORTED";
  return {
    state: st.state,
    mode: st.mode ?? r?.mode ?? null,
    objective: st.objective ?? r?.objective ?? r?.verification?.objective ?? "balanced",
    engine3,
    headline,
    goal: st.goal?.value ?? null,
    cycleNow: st.latest_cycle_id ?? 0,
    cycleMax: st.budget?.max_cycles ?? null,
    cpuUsed: st.cpu_hours_used ?? null,
    cpuMax: st.budget?.max_cpu_hours ?? null,
    wallStart: st.started_at,
    wallEnd: st.finished_at,
    wallMax: st.budget?.max_wall_clock_hours ?? null,
    block: terminal ? null : blockInfo(st.scheduler),
    stopReason: r?.stop_reason ?? st.stop_reason ?? null,
    lowDepthExploratory: r?.verification?.low_depth_exploratory === true || st.low_depth_exploratory === true,
    trust: {
      fdrUncertain: !!st.comparability_uncertain,
      suspectTrials: rows.filter((t) => t.verdict === "suspect_gain").length,
      degradedStreak: degradedStreak(cycles),
    },
  };
}

// ─────────────────────────────── stream ─────────────────────────────────────

export function buildEvents(inp: RunInputs, rows: TrialRow[]): StreamEvent[] {
  const cycles = [...(inp.cycles ?? [])].sort((a, b) => a.cycle_id - b.cycle_id);
  const byCycle = new Map<number, TrialRow[]>();
  for (const t of rows) {
    if (t.role === "baseline" || t.role === "verify" || t.role === "final") continue;
    const list = byCycle.get(t.cycleId) ?? [];
    list.push(t);
    byCycle.set(t.cycleId, list);
  }
  const hyps = inp.hypotheses ?? [];
  const legacy = rows.length === 0;
  const out: StreamEvent[] = [];

  const base = rows.find((t) => t.role === "baseline");
  if (base) out.push({ kind: "baseline", key: `b-${base.trialId}`, trial: base });

  const sched = (inp.status.scheduler?.log ?? []).map((e, i) => ({ ...e, i }));
  // A directive is read at the start of the first round that began after it was sent.
  const steerAt = new Map<number, SteeringEntry[]>();
  for (const s of inp.steering ?? []) {
    const ts = s.ts ? Date.parse(s.ts) : NaN;
    const c = cycles.find((x) => !Number.isNaN(ts) && Date.parse(x.started_at) > ts);
    if (c) steerAt.set(c.cycle_id, [...(steerAt.get(c.cycle_id) ?? []), s]);
  }
  let legacyBest = -Infinity;
  for (const c of cycles) {
    for (const [i, s] of (steerAt.get(c.cycle_id) ?? []).entries()) {
      out.push({ kind: "steer", key: `st-${c.cycle_id}-${i}`, cycleId: c.cycle_id, ts: s.ts, directive: s.directive });
    }
    const trials = byCycle.get(c.cycle_id) ?? [];
    let legacyKnob: string | undefined;
    let legacyVerdict: string | undefined;
    if (legacy) {
      for (const h of hyps) {
        const v = h.verdicts.find((x) => x.cycle_id === c.cycle_id);
        if (v) {
          legacyKnob = h.knob;
          legacyVerdict = v.verdict;
          break;
        }
      }
      legacyKnob ??= hyps.find((h) => h.first_seen_cycle === c.cycle_id)?.knob;
    }
    let improved = trials.some((t) => t.becameIncumbent);
    if (legacy && c.best_metric_value != null) {
      improved = c.best_metric_value > legacyBest && legacyBest !== -Infinity;
      legacyBest = Math.max(legacyBest, c.best_metric_value);
    }
    out.push({
      kind: "cycle",
      key: `c-${c.cycle_id}`,
      improved,
      cycleId: c.cycle_id,
      status: c.status,
      startedAt: c.started_at,
      finishedAt: c.finished_at,
      inProgress: c.finished_at == null && inp.status.state === "RUNNING",
      block: trials.find((t) => t.block)?.block ?? null,
      trials,
      legacyKnob,
      legacyVerdict,
      legacyPfm: legacy ? c.best_metric_value : undefined,
    });
    for (const e of sched.filter((x) => x.cycle === c.cycle_id)) {
      out.push({ kind: "schedule", key: `s-${e.i}`, cycleId: e.cycle, event: parseScheduleEvent(e.event) });
    }
  }
  const st = inp.status.state;
  if (st === "COMPLETED" || st === "ABORTED") {
    out.push({
      kind: "outcome",
      key: "outcome",
      stopReason: inp.results?.stop_reason ?? inp.status.stop_reason ?? null,
      decision: inp.results?.verification?.decision ?? inp.status.decision ?? null,
    });
  }
  return out.reverse();
}

// ─────────────────────────────── rows ───────────────────────────────────────

export type RoundFilter = "all" | "improved" | "rejected" | "events";

type CycleEvent = Extract<StreamEvent, { kind: "cycle" }>;

export type DisplayRow =
  | { type: "round"; key: string; e: CycleEvent }
  | { type: "fold"; key: string; from: number; to: number; rounds: CycleEvent[] }
  | { type: "event"; key: string; e: Exclude<StreamEvent, { kind: "cycle" }> };

/** A finished round that moved nothing: no new incumbent, not degraded. */
export function isQuiet(e: CycleEvent): boolean {
  return !e.improved && !e.inProgress && e.status !== "degraded" && e.finishedAt != null;
}

/**
 * Rows of the round list (newest first).
 *
 * "all" folds every run of two or more consecutive quiet rounds into one row
 * ("rounds 3–6 · 4 without improvement"); rounds that improved, degraded or
 * are in progress, and every event, always stay on their own row.
 * "improved" keeps only improving rounds; "rejected" only quiet and degraded
 * rounds, unfolded; "events" only events and degraded rounds.
 */
export function buildRows(events: StreamEvent[], filter: RoundFilter): DisplayRow[] {
  const rows: DisplayRow[] = [];
  if (filter === "improved") {
    for (const e of events) if (e.kind === "cycle" && e.improved) rows.push({ type: "round", key: e.key, e });
    return rows;
  }
  if (filter === "rejected") {
    for (const e of events)
      if (e.kind === "cycle" && (isQuiet(e) || e.status === "degraded")) rows.push({ type: "round", key: e.key, e });
    return rows;
  }
  if (filter === "events") {
    for (const e of events) {
      if (e.kind !== "cycle") rows.push({ type: "event", key: e.key, e });
      else if (e.status === "degraded") rows.push({ type: "round", key: e.key, e });
    }
    return rows;
  }
  let run: CycleEvent[] = [];
  const flush = () => {
    if (run.length >= 2) {
      const ids = run.map((r) => r.cycleId);
      rows.push({ type: "fold", key: `f-${ids[0]}`, from: Math.min(...ids), to: Math.max(...ids), rounds: run });
    } else if (run.length === 1) {
      rows.push({ type: "round", key: run[0].key, e: run[0] });
    }
    run = [];
  };
  for (const e of events) {
    if (e.kind === "cycle" && isQuiet(e)) {
      run.push(e);
      continue;
    }
    flush();
    if (e.kind === "cycle") rows.push({ type: "round", key: e.key, e });
    else rows.push({ type: "event", key: e.key, e });
  }
  flush();
  return rows;
}

/** The trial a collapsed round row speaks for: the new incumbent, else the best scored. */
export function primaryTrial(trials: TrialRow[]): TrialRow | null {
  if (trials.length === 0) return null;
  return (
    trials.find((t) => t.becameIncumbent) ??
    [...trials].sort((a, b) => (b.pfm ?? -Infinity) - (a.pfm ?? -Infinity))[0]
  );
}

// ─────────────────────────────── findings ───────────────────────────────────

export const SECTION_ORDER = ["high_leverage", "pitfalls", "not_a_lever"] as const;

export function buildFindings(scratch: ScratchEntry[] | null): Finding[] {
  return (scratch ?? []).map((e) => {
    const { body, evidence } = splitEvidence(e);
    return {
      entryId: e.entry_id,
      cycleId: e.cycle_id,
      tool: e.tool,
      section: e.section,
      body,
      evidence,
    };
  });
}

function splitEvidence(e: ScratchEntry): { body: string; evidence: string } {
  if (e.body != null) return { body: e.body, evidence: e.evidence ?? "" };
  const m = /\n+_evidence:\s*([\s\S]+?)_\s*$/.exec(e.content);
  if (!m) return { body: e.content.trim(), evidence: "" };
  return { body: e.content.slice(0, m.index).trimEnd(), evidence: m[1].trim() };
}

// ─────────────────────────────── all ────────────────────────────────────────

export function toRunView(inp: RunInputs, snap: RoleSnap = registryCache): RunView {
  const objective = inp.status.objective ?? inp.results?.objective ?? inp.results?.verification?.objective ?? "balanced";
  const v2 = isHarnessV2(inp.status, inp.worldState) || inp.trials?.harness === "v2";
  const rows = v2
    ? buildHarnessRowsForInput(inp.worldState, inp.trials, inp.status)
    : buildTrialRows(inp.trials, inp.status.incumbent_id, objective, snap);
  return {
    summary: buildSummary(inp, rows),
    events: buildEvents(inp, rows),
    trials: rows,
    findings: buildFindings(inp.scratch),
    steering: inp.steering ?? [],
  };
}

/** Compact number: integers as-is, otherwise up to two decimals. */
export function fmtNum(n: number | null | undefined): string {
  if (n == null || Number.isNaN(n)) return "—";
  return Number.isInteger(n) ? `${n}` : n.toFixed(2).replace(/\.?0+$/, "");
}

export function fmtSigned(n: number | null | undefined): string {
  if (n == null) return "—";
  return n > 0 ? `+${fmtNum(n)}` : n < 0 ? `−${fmtNum(-n)}` : "0";
}

/** Parameter value as shown in a diff; undefined → null (caller renders "default"). */
export function fmtValue(v: unknown): string | null {
  if (v === undefined || v === null) return null;
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

export function fmtP(p: number | null | undefined): string {
  if (p == null) return "—";
  return p < 0.001 ? "<0.001" : p.toPrecision(2).replace(/\.?0+$/, "");
}
