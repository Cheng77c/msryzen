import { describe, expect, it } from "vitest";

import type { GraphTab } from "@/lib/graph-doc";
import {
  COMPARE_MAX, compareReady, compareWithBase, defaultBaseline, pruneCompare, setCompareBaseline,
  toggleCompareTab, compareIds, isMultiSelectClick, nodeCompare, toggleChosenStep,
  type ChosenStep,
} from "./compareSel";

const mk = (tab_id: string, variantOf?: string): GraphTab => ({
  tab_id, title: tab_id, origin: "user", panel: "bottom-up", positions: {}, runs: [], selection: [],
  edges: [], steps: [], ...(variantOf ? { variant_of: { tab_id: variantOf } } : {}),
});
const TABS = ["a", "b", "c", "d", "e", "f", "g"].map((x) => mk(x)).concat([mk("v", "b")]);

describe("compareSel", () => {
  it("ticks and unticks; the first ticked graph is the baseline", () => {
    let s = toggleCompareTab(null, "a", TABS);
    expect(s).toEqual({ kind: "tabs", tabIds: ["a"], baseline: "a" });
    expect(compareReady(s)).toBe(false);
    s = toggleCompareTab(s, "b", TABS);
    expect(compareReady(s)).toBe(true);
    s = toggleCompareTab(s, "a", TABS);
    expect(s).toEqual({ kind: "tabs", tabIds: ["b"], baseline: "b" });   // the baseline left, the next takes over
    expect(toggleCompareTab(s, "b", TABS)).toBeNull();
  });

  it("a variant ticked beside the graph it came from is compared with that graph", () => {
    expect(defaultBaseline(["a", "v", "b"], TABS)).toBe("b");
    expect(defaultBaseline(["a", "v"], TABS)).toBe("a");               // its source is not ticked
  });

  it("keeps the user's baseline across further ticks", () => {
    let s = toggleCompareTab(toggleCompareTab(null, "a", TABS), "b", TABS);
    s = setCompareBaseline(s, "b");
    s = toggleCompareTab(s, "c", TABS);
    expect(s).toMatchObject({ baseline: "b" });
    expect(setCompareBaseline(s, "zzz")).toBe(s);                       // not a ticked graph: unchanged
  });

  it("refuses a seventh graph", () => {
    let s = null as ReturnType<typeof toggleCompareTab>;
    for (const id of ["a", "b", "c", "d", "e", "f", "g"]) s = toggleCompareTab(s, id, TABS);
    expect(s?.kind === "tabs" && s.tabIds).toHaveLength(COMPARE_MAX);
  });

  it("opens a variant against its source only when the source is open", () => {
    expect(compareWithBase(TABS.find((x) => x.tab_id === "v")!, TABS)).toEqual({
      kind: "tabs", tabIds: ["b", "v"], baseline: "b" });
    expect(compareWithBase(TABS.find((x) => x.tab_id === "v")!, TABS.filter((x) => x.tab_id !== "b"))).toBeNull();
    expect(compareWithBase(TABS[0], TABS)).toBeNull();
  });

  it("drops graphs that are no longer open and keeps the same object when nothing changed", () => {
    const s = toggleCompareTab(toggleCompareTab(null, "a", TABS), "b", TABS);
    expect(pruneCompare(s, TABS)).toBe(s);
    const pruned = pruneCompare(s, TABS.filter((x) => x.tab_id !== "a"));
    expect(pruned).toEqual({ kind: "tabs", tabIds: ["b"], baseline: "b" });
    expect(pruneCompare(s, [])).toBeNull();
  });
});

describe("compareSel: nodes chosen on the canvas (D1b)", () => {
  const st = (stepId: string, over: Partial<ChosenStep> = {}): ChosenStep =>
    ({ stepId, tool: "toppic", nodeId: `n_${stepId}`, sharded: false, ...over });

  it("only a click with Ctrl, Cmd or Shift chooses; a plain click and a missing event select", () => {
    expect(isMultiSelectClick({ ctrlKey: true })).toBe(true);
    expect(isMultiSelectClick({ metaKey: true })).toBe(true);
    expect(isMultiSelectClick({ shiftKey: true })).toBe(true);
    expect(isMultiSelectClick({ ctrlKey: false, metaKey: false, shiftKey: false })).toBe(false);
    expect(isMultiSelectClick({})).toBe(false);
    expect(isMultiSelectClick(undefined)).toBe(false);
  });

  it("chooses and releases a step in order, and ignores a seventh", () => {
    let c = toggleChosenStep([], "a");
    c = toggleChosenStep(c, "b");
    expect(c).toEqual(["a", "b"]);
    expect(toggleChosenStep(c, "a")).toEqual(["b"]);
    const six = ["1", "2", "3", "4", "5", "6"];
    expect(toggleChosenStep(six, "7")).toEqual(six);
    expect(toggleChosenStep(six, "3")).toEqual(["1", "2", "4", "5", "6"]);
  });

  it("two or more same-tool steps with a plain run make a node comparison, the first as baseline", () => {
    const r = nodeCompare([st("a"), st("b"), st("c")]);
    expect(r).toEqual({ ok: true, sel: { kind: "nodes", nodeIds: ["n_a", "n_b", "n_c"], baseline: "n_a" } });
    expect(r.ok && compareReady(r.sel)).toBe(true);
    expect(r.ok && compareIds(r.sel)).toEqual(["n_a", "n_b", "n_c"]);
  });

  it("names the first thing that stops a comparison", () => {
    expect(nodeCompare([])).toEqual({ ok: false, block: "needTwo" });
    expect(nodeCompare([st("a")])).toEqual({ ok: false, block: "needTwo" });
    expect(nodeCompare([st("a"), st("b", { nodeId: null })])).toEqual({ ok: false, block: "noRun" });
    expect(nodeCompare([st("a"), st("b", { sharded: true })])).toEqual({ ok: false, block: "sharded" });
    expect(nodeCompare([st("a"), st("b", { tool: "topfd" })])).toEqual({ ok: false, block: "mixedTool" });
  });

  it("the baseline of a node comparison can be changed to another chosen node only", () => {
    const r = nodeCompare([st("a"), st("b")]);
    const sel = r.ok ? r.sel : null;
    expect(setCompareBaseline(sel, "n_b")).toEqual({ kind: "nodes", nodeIds: ["n_a", "n_b"], baseline: "n_b" });
    expect(setCompareBaseline(sel, "n_z")).toBe(sel);
  });

  it("a node comparison is not pruned by the graphs that are open", () => {
    const r = nodeCompare([st("a"), st("b")]);
    const sel = r.ok ? r.sel : null;
    expect(pruneCompare(sel, [])).toBe(sel);
  });
});
