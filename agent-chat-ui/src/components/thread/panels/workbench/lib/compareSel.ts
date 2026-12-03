// The graphs ticked for comparison (phase 4 D1, design §5.1). Local state of the
// workbench: it is never written to the graph document, which is the shared,
// versioned write channel and not a place for a transient choice.
import type { GraphTab } from "@/lib/graph-doc";

export type CompareSel =
  | { kind: "tabs"; tabIds: string[]; baseline: string }
  | { kind: "nodes"; nodeIds: string[]; baseline: string };

/** The backend compares 2 to 6 graphs. */
export const COMPARE_MIN = 2;
export const COMPARE_MAX = 6;

/** The baseline when the user has not chosen one: the graph a ticked variant was
 *  cloned from if that one is ticked too, otherwise the first ticked graph. */
export function defaultBaseline(tabIds: readonly string[], tabs: readonly GraphTab[]): string {
  for (const id of tabIds) {
    const from = tabs.find((x) => x.tab_id === id)?.variant_of?.tab_id;
    if (from && tabIds.includes(from)) return from;
  }
  return tabIds[0] ?? "";
}

const tabsSel = (
  tabIds: string[], tabs: readonly GraphTab[], baseline?: string,
): CompareSel | null =>
  tabIds.length === 0
    ? null
    : {
        kind: "tabs",
        tabIds,
        baseline: baseline && tabIds.includes(baseline) ? baseline : defaultBaseline(tabIds, tabs),
      };

/** Tick or untick one graph; a ticked graph beyond the sixth is ignored. */
export function toggleCompareTab(
  sel: CompareSel | null, tabId: string, tabs: readonly GraphTab[],
): CompareSel | null {
  const cur = sel?.kind === "tabs" ? sel.tabIds : [];
  if (cur.includes(tabId)) {
    return tabsSel(cur.filter((x) => x !== tabId), tabs, sel?.kind === "tabs" ? sel.baseline : undefined);
  }
  if (cur.length >= COMPARE_MAX) return sel;
  return tabsSel([...cur, tabId], tabs, sel?.kind === "tabs" ? sel.baseline : undefined);
}

/** A variant against the graph it was cloned from. */
export function compareWithBase(tab: GraphTab, tabs: readonly GraphTab[]): CompareSel | null {
  const base = tab.variant_of?.tab_id;
  if (!base || !tabs.some((x) => x.tab_id === base)) return null;
  return { kind: "tabs", tabIds: [base, tab.tab_id], baseline: base };
}

/** Drop graphs that are no longer open (closed or removed); the same object comes
 *  back when nothing changed. */
export function pruneCompare(sel: CompareSel | null, tabs: readonly GraphTab[]): CompareSel | null {
  if (!sel || sel.kind !== "tabs") return sel;
  const open = new Set(tabs.map((x) => x.tab_id));
  const kept = sel.tabIds.filter((id) => open.has(id));
  if (kept.length === sel.tabIds.length) return sel;
  return tabsSel(kept, tabs, sel.baseline);
}

/** The ids a comparison is asked for: tab ids, or node ids. */
export const compareIds = (sel: CompareSel): string[] =>
  sel.kind === "tabs" ? sel.tabIds : sel.nodeIds;

export const setCompareBaseline = (sel: CompareSel | null, baseline: string): CompareSel | null =>
  sel && compareIds(sel).includes(baseline) ? { ...sel, baseline } : sel;

/** Two or more ticked graphs, or two or more chosen nodes, make the 对比 page available. */
export const compareReady = (sel: CompareSel | null): sel is CompareSel =>
  !!sel && compareIds(sel).length >= COMPARE_MIN;

// ── Nodes chosen on the canvas (phase 4 D1b, design §5.2) ───────────────────
// A click with Ctrl, Cmd or Shift on a node adds it to, or takes it from, the
// chosen nodes; a plain click still selects the one node. The choice is local
// state of the workbench and, like the ticked graphs, never written to the graph
// document.

/** A click that chooses nodes instead of selecting one. */
export const isMultiSelectClick = (
  e: { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean } | null | undefined,
): boolean => !!e && !!(e.ctrlKey || e.metaKey || e.shiftKey);

/** Choose or release one step; a step beyond the sixth is ignored. */
export function toggleChosenStep(chosen: readonly string[], stepId: string): string[] {
  if (chosen.includes(stepId)) return chosen.filter((x) => x !== stepId);
  return chosen.length >= COMPARE_MAX ? [...chosen] : [...chosen, stepId];
}

export type ChosenStep = {
  stepId: string;
  tool: string;
  /** The run the canvas shows for the step; null when it has none. */
  nodeId: string | null;
  /** The step fans out into several runs. */
  sharded: boolean;
};

/** Why the chosen nodes cannot be compared, in the order the user can fix it. */
export type NodeCompareBlock = "needTwo" | "noRun" | "sharded" | "mixedTool";

/** The comparison the chosen nodes make, or the reason they make none. The
 *  backend aligns nodes of one tool by name, so nodes of two tools are refused
 *  here rather than sent. */
export function nodeCompare(
  chosen: readonly ChosenStep[],
): { ok: true; sel: Extract<CompareSel, { kind: "nodes" }> } | { ok: false; block: NodeCompareBlock } {
  if (chosen.length < COMPARE_MIN) return { ok: false, block: "needTwo" };
  if (chosen.some((c) => c.sharded)) return { ok: false, block: "sharded" };
  const ids = chosen.map((c) => c.nodeId);
  if (ids.some((id) => !id)) return { ok: false, block: "noRun" };
  if (new Set(chosen.map((c) => c.tool)).size > 1) return { ok: false, block: "mixedTool" };
  const nodeIds = ids as string[];
  return { ok: true, sel: { kind: "nodes", nodeIds, baseline: nodeIds[0] } };
}
