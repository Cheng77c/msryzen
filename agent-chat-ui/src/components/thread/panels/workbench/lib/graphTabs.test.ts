import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  pickQuickTabs,
  pruneRecent,
  rankByRecency,
  readRecent,
  recentKey,
  runStateOf,
  tabDotOf,
  touchRecent,
  writeRecent,
} from "./graphTabs";
import { normalizeRunSummary } from "@/lib/run-summary";
import { GENERATED } from "../../../../../contracts/load";

const tab = (id: string, updated_at?: string) => ({ tab_id: id, updated_at });
const ids = (xs: { tab_id: string }[]) => xs.map((x) => x.tab_id);

describe("pickQuickTabs", () => {
  const tabs = ["a", "b", "c", "d", "e", "f"].map((id) => tab(id));

  it("shows everything when there are no more than four", () => {
    expect(ids(pickQuickTabs(tabs.slice(0, 4), [], "a"))).toEqual(["a", "b", "c", "d"]);
  });

  it("takes the four most recently used, in document order", () => {
    expect(ids(pickQuickTabs(tabs, ["f", "b", "e", "c", "a"], "f"))).toEqual(["b", "c", "e", "f"]);
  });

  it("always includes the active graph", () => {
    expect(ids(pickQuickTabs(tabs, ["a", "b", "c", "d"], "f"))).toEqual(["a", "b", "c", "f"]);
  });

  it("falls back to document order with no history", () => {
    expect(ids(pickQuickTabs(tabs, [], "e"))).toEqual(["a", "b", "c", "e"]);
  });

  it("ignores ids of graphs that no longer exist", () => {
    expect(ids(pickQuickTabs(tabs, ["gone", "x", "f"], "a"))).toEqual(["a", "b", "c", "f"]);
  });
});

describe("rankByRecency", () => {
  it("used first, then latest edit, then document order", () => {
    const tabs = [
      tab("a", "2026-10-01T00:00:00Z"),
      tab("b", "2026-10-02T00:00:00Z"),
      tab("c"),
      tab("d", "2026-09-01T00:00:00Z"),
    ];
    expect(ids(rankByRecency(tabs, ["d"]))).toEqual(["d", "b", "a", "c"]);
  });
});

describe("recent list", () => {
  afterEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  it("moves to front and prunes closed graphs", () => {
    expect(touchRecent(["a", "b", "c"], "c")).toEqual(["c", "a", "b"]);
    expect(pruneRecent(["a", "b", "c"], new Set(["a", "c"]))).toEqual(["a", "c"]);
  });

  it("round-trips through localStorage under a per-thread key", () => {
    writeRecent("th1", ["x", "y"]);
    expect(window.localStorage.getItem(recentKey("th1"))).toBe('["x","y"]');
    expect(readRecent("th1")).toEqual(["x", "y"]);
    expect(readRecent("th2")).toEqual([]);
    expect(readRecent(null)).toEqual([]);
  });

  it("survives storage that throws or holds garbage", () => {
    window.localStorage.setItem(recentKey("th1"), "{not json");
    expect(readRecent("th1")).toEqual([]);
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(readRecent("th1")).toEqual([]);
    expect(() => writeRecent("th1", ["a"])).not.toThrow();
  });
});

describe("runStateOf", () => {
  const m = (o: Record<string, string>) =>
    new Map(Object.entries(o).map(([k, status]) => [k, { status }]));

  it("running beats failed; completed is idle", () => {
    expect(runStateOf(m({ a: "FAILED", b: "RUNNING" }), new Set(["a", "b"]))).toBe("running");
    expect(runStateOf(m({ a: "FAILED", b: "COMPLETED" }), new Set(["a", "b"]))).toBe("failed");
    expect(runStateOf(m({ a: "COMPLETED", b: "CANCELLED" }), new Set(["a", "b"]))).toBeNull();
  });

  it("ignores steps no longer on the graph", () => {
    expect(runStateOf(m({ gone: "FAILED", a: "COMPLETED" }), new Set(["a"]))).toBeNull();
  });
});

describe("runStateOf with the back end's own tab state (P5-N2)", () => {
  const m = (o: Record<string, string>) =>
    new Map(Object.entries(o).map(([k, status]) => [k, { status }]));
  const live = (state: string) => new Map([["a", { status: "RUNNING", state }]]);
  const schema = JSON.parse(
    readFileSync(join(GENERATED, "dag-tab-status.json"), "utf8"),
  );

  // DESIGN table A, one row per state the schema allows. A state added to the schema without a
  // row here fails the second test, so it cannot reach the screen undecided.
  const DOT: Record<string, string | null> = {
    idle: null, closed: null, not_run: null, completed: null, cancelled: null, interrupted: null,
    skipped: null, unknown: null,
    queued: null, running: "recorded", cancelling: null,
    needs_decision: "decision", failed: "failed",
  };
  it.each(Object.entries(DOT))("tab state %s draws %s", (state, dot) => {
    expect(runStateOf(m({}), new Set(), state)).toBe(dot);
  });
  it("covers every tab state of the schema", () => {
    expect(Object.keys(DOT).sort()).toEqual([...schema.properties.tab_state.enum].sort());
  });

  it("the back end's word beats the steps: a graph recorded as running with nothing in flight is not idle", () => {
    expect(runStateOf(m({ a: "COMPLETED" }), new Set(["a"]), "running")).toBe("recorded");
    expect(runStateOf(m({ a: "RUNNING" }), new Set(["a"]), "completed")).toBeNull();
  });
  it("a step in flight makes it plainly running; steps no longer on the graph do not matter", () => {
    expect(runStateOf(live("running"), new Set(), "running")).toBe("running");
    expect(runStateOf(live("queued"), new Set(), "queued")).toBe("running");
    expect(runStateOf(live("cancelling"), new Set(), "cancelling")).toBe("running");
  });
  it("without a tab state the old derivation stands", () => {
    expect(runStateOf(m({ a: "RUNNING" }), new Set(["a"]), undefined)).toBe("running");
    expect(runStateOf(m({ a: "FAILED" }), new Set(["a"]), null)).toBe("failed");
  });
});

describe("tabDotOf (tab-session-naming-a §2.1)", () => {
  const sum = (status: string, over: object = {}) =>
    normalizeRunSummary({ status, modified_since_run: false, ...over });
  it("the old live states decide first", () => {
    expect(tabDotOf("running", sum("completed"), true, false)).toBe("running");
    expect(tabDotOf("failed", sum("completed"), true, false)).toBe("failed");
    expect(tabDotOf("decision", sum("not_run"), true, false)).toBe("decision");
  });
  it("last run completed, nothing changed: completed", () => {
    expect(tabDotOf(null, sum("completed"), true, false)).toBe("completed");
  });
  it("completed but edited since: modified; modified_since_run null: still completed", () => {
    expect(tabDotOf(null, sum("completed", { modified_since_run: true }), true, false)).toBe("modified");
    expect(tabDotOf(null, sum("completed", { modified_since_run: null }), true, false)).toBe("completed");
  });
  it("steps but never run: notRun; no steps: nothing", () => {
    expect(tabDotOf(null, sum("not_run"), true, false)).toBe("notRun");
    expect(tabDotOf(null, sum("not_run"), false, false)).toBeNull();
  });
  it("a finished run outranks data to choose (the run had its data)", () => {
    expect(tabDotOf(null, sum("completed"), true, true)).toBe("completed");
    expect(tabDotOf(null, sum("completed", { modified_since_run: true }), true, true)).toBe("modified");
  });
  it("data to choose shows before 'never run'", () => {
    expect(tabDotOf(null, sum("not_run"), true, true)).toBe("needsData");
  });
  it("no summary (an older back end): nothing new appears", () => {
    expect(tabDotOf(null, null, true, false)).toBeNull();
    expect(tabDotOf(null, undefined, true, true)).toBe("needsData");
  });
});
