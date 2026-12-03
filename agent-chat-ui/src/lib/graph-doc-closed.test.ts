import { describe, expect, it } from "vitest";

import {
  closeTabIn,
  closedTabs,
  normalizeTab,
  openTabs,
  reopenTabIn,
  resolveActiveTabId,
  type GraphDocV3,
  type GraphTab,
} from "./graph-doc";

const tab = (id: string, over: Partial<GraphTab> = {}): GraphTab => ({
  tab_id: id, panel: "bottom-up", title: id, origin: "user", steps: [{ step_id: "s", tool: "msconvert" }],
  edges: [], positions: { s: { x: 1, y: 2 } }, runs: [{ job_group_id: `jg-${id}` }], selection: [], ...over,
});
const doc = (tabs: GraphTab[], active: string | null, over: Partial<GraphDocV3> = {}): GraphDocV3 => ({
  schema_version: 3, active_tab_id: active, panel_active: { "top-down": null, "bottom-up": active }, tabs, ...over,
});

describe("closing a tab only marks it", () => {
  it("keeps the tab, its steps and its runs; sets closed_at", () => {
    const d = closeTabIn(doc([tab("a"), tab("b")], "a"), "b", "2026-10-03T00:00:00Z");
    expect(d.tabs.map((t) => t.tab_id)).toEqual(["a", "b"]);
    const b = d.tabs.find((t) => t.tab_id === "b")!;
    expect(b.closed_at).toBe("2026-10-03T00:00:00Z");
    expect(b.steps).toHaveLength(1);
    expect(b.runs).toEqual([{ job_group_id: "jg-b" }]);
  });

  it("moves active_tab_id and panel_active off the closed tab", () => {
    const d = closeTabIn(doc([tab("a"), tab("b")], "b"), "b", "2026-10-03T00:00:00Z");
    expect(d.active_tab_id).toBe("a");
    expect(d.panel_active?.["bottom-up"]).toBe("a");
  });

  it("leaves the active tab alone when another one is closed", () => {
    const d = closeTabIn(doc([tab("a"), tab("b")], "a"), "b", "2026-10-03T00:00:00Z");
    expect(d.active_tab_id).toBe("a");
  });

  it("with the last open tab closed, nothing points anywhere", () => {
    const d = closeTabIn(doc([tab("a")], "a"), "a", "2026-10-03T00:00:00Z");
    expect(d.active_tab_id).toBeNull();
    expect(d.panel_active?.["bottom-up"]).toBeNull();
    expect(openTabs(d)).toHaveLength(0);
    expect(closedTabs(d)).toHaveLength(1);
  });
});

describe("reopening", () => {
  it("removes only the mark: the tab is otherwise what it was when closed", () => {
    const before = tab("b", { title: "关闭前", selection: ["s"] });
    const closed = closeTabIn(doc([tab("a"), before], "a"), "b", "2026-10-03T00:00:00Z");
    const reopened = reopenTabIn(closed, "b");
    const b = reopened.tabs.find((t) => t.tab_id === "b")!;
    expect(b).toEqual(before);
    expect("closed_at" in b).toBe(false);
  });
});

describe("closed tabs list", () => {
  it("newest closed first; an unreadable closed_at sorts last and does not throw", () => {
    const d = doc([
      tab("old", { closed_at: "2026-10-01T00:00:00Z" }),
      tab("bad", { closed_at: "not-a-date" }),
      tab("new", { closed_at: "2026-10-02T00:00:00Z" }),
    ], null);
    expect(closedTabs(d).map((t) => t.tab_id)).toEqual(["new", "old", "bad"]);
  });
});

describe("the active tab is never a closed tab", () => {
  it("falls back to the agent's tab, then to the first open tab", () => {
    const tabs = [tab("a", { closed_at: "2026-10-03T00:00:00Z" }), tab("x"), tab("y")];
    expect(resolveActiveTabId(doc(tabs, "a", { agent_tab_id: "y" }))).toBe("y");
    expect(resolveActiveTabId(doc(tabs, "a"))).toBe("x");
    expect(resolveActiveTabId(doc(tabs, null, { panel_active: {} }))).toBe("x");
  });
  it("is null when every tab is closed", () => {
    expect(resolveActiveTabId(doc([tab("a", { closed_at: "2026-10-03T00:00:00Z" })], "a"))).toBeNull();
  });
});

describe("a damaged tab record", () => {
  it("is repaired in the copy it hands out; a record without tab_id is dropped", () => {
    const broken = { tab_id: "z", panel: "bottom-up", title: 7, steps: "nope", closed_at: 12345 } as unknown as GraphTab;
    const t = normalizeTab(broken)!;
    expect(Array.isArray(t.steps)).toBe(true);
    expect(Array.isArray(t.edges)).toBe(true);
    expect(typeof t.title).toBe("string");
    expect(normalizeTab({ title: "no id" })).toBeNull();
    const d = doc([broken, { title: "no id" } as unknown as GraphTab, tab("ok")], "ok");
    expect(closedTabs(d).map((x) => x.tab_id)).toEqual(["z"]); // truthy closed_at counts as closed, as on the backend
    expect(openTabs(d).map((x) => x.tab_id)).toEqual(["ok"]);
  });
  it("returns a sound tab unchanged", () => {
    const t = tab("a");
    expect(normalizeTab(t)).toBe(t);
  });
});

import { rebaseOnServer, tabKeyOf, type GraphPanel } from "./graph-doc";

const ptab = (id: string, panel: GraphPanel, over: Partial<GraphTab> = {}): GraphTab => ({ ...tab(id), panel, ...over });
const noOps = { lifecycle: [], touched: new Set<string>() };

describe("tabs are matched by (panel, tab_id)", () => {
  const both = () => doc([ptab("x", "bottom-up"), ptab("x", "top-down")], "x");
  it("closing the bottom-up tab leaves the top-down one of the same id open", () => {
    const d = closeTabIn(both(), "x", "2026-10-03T00:00:00Z", "bottom-up");
    expect(d.tabs.find((t) => t.panel === "bottom-up")!.closed_at).toBeTruthy();
    expect(d.tabs.find((t) => t.panel === "top-down")!.closed_at ?? null).toBeNull();
  });
  it("reopening one panel's tab does not reopen the other", () => {
    const closedBoth = both();
    closedBoth.tabs = closedBoth.tabs.map((t) => ({ ...t, closed_at: "2026-10-03T00:00:00Z" }));
    const d = reopenTabIn(closedBoth, "x", "top-down");
    expect(d.tabs.find((t) => t.panel === "top-down")!.closed_at ?? null).toBeNull();
    expect(d.tabs.find((t) => t.panel === "bottom-up")!.closed_at).toBeTruthy();
  });
});

describe("non-object records in the tab list", () => {
  it("are skipped by close and reopen instead of crashing them", () => {
    const d = doc([null as unknown as GraphTab, "str" as unknown as GraphTab, tab("a"), tab("b", { closed_at: "2026-10-03T00:00:00Z" })], "a");
    const closed = closeTabIn(d, "a", "2026-10-03T01:00:00Z", "bottom-up");
    expect(closed.tabs.find((t) => t && (t as GraphTab).tab_id === "a")!.closed_at).toBeTruthy();
    const reopened = reopenTabIn(d, "b", "bottom-up");
    expect(reopened.tabs.find((t) => t && (t as GraphTab).tab_id === "b")!.closed_at ?? null).toBeNull();
  });
});

describe("rebaseOnServer: the server is the base, local operations are replayed", () => {
  const T0 = "2026-10-03T00:00:00Z";
  it("window 1 closed A on the server; this window edited B: A stays closed", () => {
    const local = doc([tab("a"), tab("b", { title: "edited" })], "b");
    const server = doc([tab("a", { closed_at: T0 }), tab("b")], "b");
    const d = rebaseOnServer(local, server, { lifecycle: [], touched: new Set([tabKeyOf("bottom-up", "b")]) });
    expect(d.tabs.find((t) => t.tab_id === "a")!.closed_at).toBe(T0);
    expect(d.tabs.find((t) => t.tab_id === "b")!.title).toBe("edited");
  });
  it("window 1 reopened A on the server; this window edited B: A stays open", () => {
    const local = doc([tab("a", { closed_at: T0 }), tab("b", { title: "edited" })], "b");
    const server = doc([tab("a"), tab("b")], "b");
    const d = rebaseOnServer(local, server, { lifecycle: [], touched: new Set([tabKeyOf("bottom-up", "b")]) });
    expect(d.tabs.find((t) => t.tab_id === "a")!.closed_at ?? null).toBeNull();
  });
  it("this window's own close and reopen are replayed in order", () => {
    const server = doc([tab("a"), tab("b", { closed_at: T0 })], "a");
    const local = doc([tab("a", { closed_at: "L1" }), tab("b")], null);
    const d = rebaseOnServer(local, server, { lifecycle: [
      { kind: "close", panel: "bottom-up", tab_id: "a", at: "L1" },
      { kind: "reopen", panel: "bottom-up", tab_id: "b", at: "" },
    ], touched: new Set() });
    expect(d.tabs.find((t) => t.tab_id === "a")!.closed_at).toBe("L1");
    expect(d.tabs.find((t) => t.tab_id === "b")!.closed_at ?? null).toBeNull();
    expect(d.active_tab_id).toBe("b"); // the pointer never names a closed tab
  });
  it("keeps server-only tabs and the server's agent_tab_id", () => {
    const server = doc([tab("a"), tab("g", { origin: "agent" })], "a", { agent_tab_id: "g" });
    const d = rebaseOnServer(doc([tab("a")], "a"), server, noOps);
    expect(d.tabs.map((t) => t.tab_id)).toEqual(["a", "g"]);
    expect(d.agent_tab_id).toBe("g");
  });
});
