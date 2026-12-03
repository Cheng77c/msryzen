// Which graphs the workbench header offers as quick tabs, and what state dot
// each graph carries. Pure helpers; the hooks that feed them live beside the
// components that use them.
//
// "Recently used" is a per-thread list of tab ids, newest first, kept in
// localStorage. It is a convenience: when storage is unavailable (private
// window, blocked site data) the list stays empty and the quick tabs fall back
// to the document's tab order.

import { summaryDot, type RunSummary } from "@/lib/run-summary";

/** The state a graph's dot shows; null draws no dot. */
export type GraphTabState =
  | "running" | "recorded" | "failed" | "needsData" | "decision"
  | "completed" | "notRun" | "modified" | null;

/** Quick tabs shown in the header, the active one always among them. */
export const QUICK_TAB_COUNT = 4;
/** More than anyone switches between; keeps the stored list small. */
const RECENT_CAP = 50;

/** Node statuses that count as a run still under way. CANCEL_REQUESTED is in:
 *  the process has not stopped yet. */
const RUNNING = new Set(["RUNNING", "QUEUED", "PENDING", "CANCEL_REQUESTED"]);

export const recentKey = (threadId: string) => `wb.recentTabs.${threadId}`;

export function readRecent(threadId: string | null | undefined): string[] {
  if (!threadId) return [];
  try {
    const raw = window.localStorage.getItem(recentKey(threadId));
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === "string") : [];
  } catch {
    return [];
  }
}

export function writeRecent(threadId: string | null | undefined, ids: readonly string[]): void {
  if (!threadId) return;
  try {
    window.localStorage.setItem(recentKey(threadId), JSON.stringify(ids));
  } catch {
    /* storage unavailable: the list lives in memory for this session only */
  }
}

/** `id` moved to the front. */
export function touchRecent(ids: readonly string[], id: string): string[] {
  return [id, ...ids.filter((x) => x !== id)].slice(0, RECENT_CAP);
}

/** Only the ids of graphs that still exist. */
export function pruneRecent(ids: readonly string[], live: ReadonlySet<string>): string[] {
  return ids.filter((x) => live.has(x));
}

/**
 * The quick tabs: the `count` most recently used graphs, the active one always
 * included, in the document's order — so a click does not reshuffle the strip.
 * Graphs never used here rank after used ones, in document order.
 */
export function pickQuickTabs<T extends { tab_id: string }>(
  tabs: readonly T[],
  recent: readonly string[],
  activeId: string | null,
  count: number = QUICK_TAB_COUNT,
): T[] {
  if (tabs.length <= count) return [...tabs];
  const ranked = rankByRecency(tabs, recent).map((t) => t.tab_id);
  const chosen = new Set<string>();
  if (activeId && tabs.some((t) => t.tab_id === activeId)) chosen.add(activeId);
  for (const id of ranked) {
    if (chosen.size >= count) break;
    chosen.add(id);
  }
  return tabs.filter((t) => chosen.has(t.tab_id));
}

/** Most recently used first; then latest edit; then document order. */
export function rankByRecency<
  T extends { tab_id: string; updated_at?: string; created_at?: string },
>(tabs: readonly T[], recent: readonly string[]): T[] {
  const rank = new Map(recent.map((id, i) => [id, i]));
  const edited = (t: T) => Date.parse(t.updated_at ?? t.created_at ?? "") || 0;
  return tabs
    .map((t, i) => ({ t, i }))
    .sort((a, b) => {
      const ra = rank.get(a.t.tab_id) ?? Infinity;
      const rb = rank.get(b.t.tab_id) ?? Infinity;
      if (ra !== rb) return ra - rb;
      const ea = edited(a.t);
      const eb = edited(b.t);
      if (ea !== eb) return eb - ea;
      return a.i - b.i;
    })
    .map(({ t }) => t);
}

/** Step states (DESIGN table B) in which a step is in flight. */
const LIVE_STEP_STATES = new Set(["queued", "running", "cancelling"]);

/**
 * A graph's run state for its dot (`/dag-tab-status`).
 *
 * With the back end's own `tabState` (DESIGN table A) its word decides: a run waiting for a
 * decision, a failed run, and a run under way (queued, running, cancelling). A run the table
 * records as under way while no step is in flight draws "recorded" (the table says so, nothing
 * shows it), never the plain "running". Steps in flight are read from their own `state`, whether
 * or not they are still on the graph.
 *
 * Without it (an older back end) the old derivation stands: running while any step is in
 * flight, failed when a step's latest run failed. Steps no longer on the graph are ignored there
 * — a failure of a deleted step is not this graph's problem any more.
 */
export function runStateOf(
  statusByStep: ReadonlyMap<string, { status: string; state?: string }>,
  stepIds: ReadonlySet<string>,
  tabState?: string | null,
): "running" | "recorded" | "failed" | "decision" | null {
  if (typeof tabState === "string") {
    switch (tabState) {
      case "needs_decision": return "decision";
      case "failed": return "failed";
      case "queued":
      case "running":
      case "cancelling": {
        for (const node of statusByStep.values()) {
          if (node.state ? LIVE_STEP_STATES.has(node.state) : RUNNING.has(node.status)) return "running";
        }
        // Only table A6 (running, nothing in flight) is worded "recorded as running". A queued run
        // with no node yet (A4) and a stop with nothing left going (A7) draw no dot, as before.
        return tabState === "running" ? "recorded" : null;
      }
      default: return null;
    }
  }
  let failed = false;
  for (const [stepId, node] of statusByStep) {
    if (!stepIds.has(stepId)) continue;
    if (RUNNING.has(node.status)) return "running";
    if (node.status === "FAILED" || node.status === "SUBMIT_FAILED") failed = true;
  }
  return failed ? "failed" : null;
}

/**
 * The dot of one graph. The old states decide first (a run under way, a failure and a decision
 * are what the user acts on); then the back end's `run_summary` adds "completed", "modified" and
 * "notRun"; a graph that lacks data to choose shows that before "never run". Without a summary
 * (an older back end) nothing here changes.
 */
export function tabDotOf(
  live: "running" | "recorded" | "failed" | "decision" | null | undefined,
  summary: RunSummary | null | undefined,
  hasSteps: boolean,
  needsData: boolean,
): GraphTabState {
  if (live) return live;
  const sd = summaryDot(summary ?? null, hasSteps);
  if (sd === "completed" || sd === "modified") return sd;
  if (needsData) return "needsData";
  return sd;
}
