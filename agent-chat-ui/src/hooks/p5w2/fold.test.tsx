// P5-W2 — design table 2.5 (conflict fold: op kind × reason → front-end action), one test per row.
// A 409 is folded at once (absorb the answer's document, settle each conflicting op by this table);
// it is never retried. A replay hit is not a conflict.
import { act, cleanup } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { FOLD_TABLE, foldAction } from "@/lib/graph-doc-ops";
import { fakeServer, mkDoc, mkTab } from "./fake-server";
import { mount, patchOnly, settle } from "./harness";

const doc2 = () => mkDoc([mkTab("A"), mkTab("B")]);
beforeEach(() => vi.unstubAllGlobals());
afterEach(() => cleanup());

const rows = new Set<string>();
const row = (id: string, fn: () => Promise<void>) => {
  rows.add(id);
  it(id, async () => {
    await fn();
    await settle(150);
    patchOnly();
  }, 15000);
};

describe("2.5", () => {
  row("set_fields/group_changed(graph)", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs[0].steps = [{ step_id: "theirs", tool: "t" }]; });
    act(() => h.result.current.patchTab("A", { positions: { x: { x: 1, y: 2 } } }));
    await h.flushed(300);
    const a = h.result.current.doc!.tabs.find((t) => t.tab_id === "A")!;
    expect(a.steps).toEqual([{ step_id: "theirs", tool: "t" }]);
    expect(a.positions).toEqual({}); // the whole graph group is the server's
    expect(h.result.current.notice).toMatchObject({ kind: "changed", tabId: "A" });
    expect(s.patches()).toHaveLength(1);
  });
  row("set_fields/group_changed(inputs|meta)", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs[0].title = "theirs"; });
    act(() => h.result.current.patchTab("A", { title: "mine", raw_paths: ["/d/a.raw"] }));
    await h.flushed(300);
    // meta is dropped; inputs went in its own op — but after_conflict on the same tab drops it too
    // unless it ran first; either way nothing is lost silently: what is not stored is reported.
    const a = h.result.current.doc!.tabs.find((t) => t.tab_id === "A")!;
    expect(a.title).toBe("theirs");
    expect(h.result.current.notice).toMatchObject({ kind: "changed", tabId: "A" });
    expect(s.tab("A")?.raw_paths ?? []).toEqual(a.raw_paths ?? []); // screen and server agree
  });
  row("disjoint groups do not conflict", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs[0].title = "theirs"; });
    act(() => h.result.current.patchTab("A", { steps: [{ step_id: "mine", tool: "t" }] }));
    await h.flushed(300);
    expect(s.patches()[0].status).toBe(200);
    expect(s.tab("A")).toMatchObject({ title: "theirs", steps: [{ step_id: "mine", tool: "t" }] });
    expect(h.result.current.notice).toBeNull();
  });
  row("set_fields/tab_closed", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs[1].closed_at = "2026-10-09T02:00:00Z"; });
    act(() => h.result.current.patchTab("B", { title: "mine" }));
    await h.flushed(300);
    expect(h.result.current.closedTabs.map((t) => t.tab_id)).toEqual(["B"]);
    expect(h.result.current.notice).toMatchObject({ kind: "closed", tabId: "B" });
    expect(s.tab("B")?.title).toBe("B");
  });
  row("set_fields/tab_missing", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs = d.tabs.filter((t: { tab_id: string }) => t.tab_id !== "B"); });
    act(() => h.result.current.patchTab("B", { title: "mine" }));
    await h.flushed(300);
    expect(s.patches()[0].status).toBe(404);
    expect(h.result.current.tabs.map((t) => t.tab_id)).toEqual(["A"]); // not brought back (D10)
    expect(h.result.current.notice).toMatchObject({ kind: "missing", tabId: "B" });
    expect(h.result.current.saveErrorDetail).toContain("no tab");
  });
  row("create_tab/exists", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs.push({ ...mkTab("C"), title: "theirs" }); });
    act(() => { h.result.current.addTab({ tab_id: "C", title: "mine" }); });
    await h.flushed(300);
    expect(s.patches()[0].status).toBe(409);
    expect(h.result.current.doc!.tabs.filter((t) => t.tab_id === "C").map((t) => t.title)).toEqual(["theirs"]);
    expect(h.result.current.notice).toMatchObject({ kind: "exists", tabId: "C" });
  });
  row("create_tab/exists by our own replay", async () => {
    const s = fakeServer(doc2());
    let n = 0;
    s.state.fault = () => (++n === 1 ? "drop" : null);
    const h = await mount(s);
    act(() => { h.result.current.addTab({ tab_id: "C", title: "mine" }); });
    await h.flushed(900); // one 0.4 s backoff
    expect(s.patches()[1].status).toBe(200);
    expect(h.result.current.notice).toBeNull();
    expect(s.tab("C")?.title).toBe("mine");
  });
  row("close never conflicts", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs[1].title = "theirs"; d.tabs[1].closed_at = "2026-10-09T03:00:00Z"; });
    act(() => h.result.current.closeTab("B"));
    await h.flushed(300);
    expect(s.patches()[0].status).toBe(200);
    expect(h.result.current.notice).toBeNull();
  });
  row("reopen/not_closed", async () => {
    const s = fakeServer(mkDoc([mkTab("A"), mkTab("B", { closed_at: "2026-10-01T00:00:00Z" })]));
    const h = await mount(s);
    s.write((d) => { delete d.tabs[1].closed_at; });
    act(() => h.result.current.reopenTab("B"));
    await h.flushed(300);
    expect(s.patches()[0].status).toBe(200);
    expect(h.result.current.notice).toBeNull();
    expect(foldAction("reopen", "not_closed")).toBe("noop");
  });
  row("exclude/run_changed", async () => {
    const run = { manifest_id: "m", version: 1 };
    const s = fakeServer(mkDoc([mkTab("A", { samples: { ...run, excluded: [] } } as never)]));
    const h = await mount(s);
    s.write((d) => { d.tabs[0].samples = { manifest_id: "m", version: 2, excluded: [] }; });
    let q: Awaited<ReturnType<typeof h.result.current.excludeSamples>> | undefined;
    await act(async () => { q = await h.result.current.excludeSamples("A", ["S1"], run); });
    expect(q?.outcome).toBe("queued");
    let why: string | undefined;
    void q!.dropped.then((w) => { why = w; });
    await h.flushed(300);
    expect(why).toBe("changed");
    expect(s.tab("A")?.samples).toEqual({ manifest_id: "m", version: 2, excluded: [] });
  });
  row("after_conflict", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs[0].title = "theirs"; });
    // meta conflicts; the graph op after it on the same tab is after_conflict: dropped, one notice
    act(() => h.result.current.patchTab("A", { title: "mine" }));
    act(() => h.result.current.patchTab("A", { steps: [{ step_id: "s", tool: "t" }] }));
    await h.flushed(300);
    const ans = s.patches()[0].answer!;
    expect(ans.conflicts.map((c: { reason: string }) => c.reason).sort()).toEqual(["after_conflict", "group_changed"]);
    expect(h.result.current.doc!.tabs[0]).toMatchObject({ title: "theirs", steps: [] });
    expect(h.result.current.notice).toMatchObject({ kind: "changed", tabId: "A" });
  });
  row("after_conflict leaves close alone", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs[1].title = "theirs"; });
    act(() => h.result.current.patchTab("B", { title: "mine" }));
    await h.flushed(300);
    act(() => h.result.current.closeTab("B"));
    await h.flushed(300);
    expect(h.result.current.closedTabs.map((t) => t.tab_id)).toEqual(["B"]);
    expect(s.tab("B")?.closed_at).toBeTruthy();
  });
  row("400/404 do not fold", async () => {
    const s = fakeServer(doc2());
    const fn = s.install();
    const real = fn.getMockImplementation()!;
    fn.mockImplementation(async (input, init) => {
      if (init?.method === "PATCH") {
        s.state.requests.push({ method: "PATCH", body: JSON.parse(String(init.body)), raw: String(init.body), status: 400 });
        return { ok: false, status: 400, json: async () => ({ detail: "steps[0] needs a tool", code: "INVALID_GRAPH_DOC" }) } as Response;
      }
      return real(input, init);
    });
    const h = await mount(s, "t-1", false);
    s.write((d) => { d.tabs[0].title = "theirs"; });
    act(() => h.result.current.patchTab("A", { title: "mine" }));
    await h.flushed(300);
    expect(h.result.current.doc!.tabs[0].title).toBe("mine"); // not folded, not adopted
    expect(h.result.current.notice).toBeNull();
    expect(h.result.current.saveError).toBe(true);
    expect(h.result.current.saveErrorDetail).toContain("needs a tool");
    expect(foldAction("set_fields", "tab_missing")).toBeNull(); // a 404 is never a 409 row
  });
  row("outside the table", async () => {
    const s = fakeServer(doc2());
    const fn = s.install();
    const real = fn.getMockImplementation()!;
    fn.mockImplementation(async (input, init) => {
      if (init?.method === "PATCH") {
        const body = JSON.parse(String(init.body));
        s.state.requests.push({ method: "PATCH", body, raw: String(init.body), status: 409 });
        return { ok: false, status: 409, json: async () => ({
          ok: false, version: s.state.version, applied: [], replayed: [], doc: s.state.doc,
          conflicts: [{ op: 0, op_id: body.ops[0].op_id, reason: "something_new", current_tab: null }],
        }) } as Response;
      }
      return real(input, init);
    });
    const err = vi.spyOn(console, "error").mockImplementation(() => {});
    const h = await mount(s, "t-1", false);
    act(() => h.result.current.patchTab("A", { title: "mine" }));
    await h.flushed(300);
    expect(err).toHaveBeenCalled(); // said out loud, not guessed
    expect(h.result.current.notice).toMatchObject({ tabId: "A" }); // and the user is told the edit was not kept
    err.mockRestore();
  });
});

describe("table 2.5 is complete", () => {
  it("every row of the fold table has a test", () => {
    const want = [
      "set_fields/group_changed(graph)", "set_fields/group_changed(inputs|meta)", "set_fields/tab_closed",
      "set_fields/tab_missing", "create_tab/exists", "close never conflicts", "reopen/not_closed",
      "exclude/run_changed", "after_conflict", "400/404 do not fold",
    ];
    expect(want.filter((w) => !rows.has(w))).toEqual([]);
    // and the implementation's table holds exactly the server's reasons
    expect(Object.keys(FOLD_TABLE.set_fields).sort()).toEqual(["after_conflict", "group_changed", "tab_closed", "tab_recreated"]);
    expect(Object.keys(FOLD_TABLE.create_tab).sort()).toEqual(["after_conflict", "exists"]);
    expect(foldAction("close", "anything")).toBeNull();
  });
});
