// P5-W2 — design table 2.3 (what is this window's own, what is the document's), one test per row,
// plus 2.3a: every chat message carries the sending window's {panel, tab_id, selection}.
import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import Ajv2020 from "ajv/dist/2020.js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useGraphDocSync } from "@/hooks/use-graph-doc-sync";
import { currentHint, withWorkbenchHint, VIEW_URL_PARAM } from "@/lib/workbench-view";
import { fakeServer, mkDoc, mkTab } from "./fake-server";
import { mount, patchOnly, settle } from "./harness";

const doc3 = (over = {}) => mkDoc([mkTab("A"), mkTab("B"), mkTab("C")], over);

beforeEach(() => {
  vi.unstubAllGlobals();
  window.sessionStorage.clear();
  window.history.replaceState(null, "", "/");
});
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

describe("2.3 — the active tab is the window's", () => {
  row("active: URL query first", async () => {
    window.sessionStorage.setItem("wb.view.t-1", JSON.stringify({ active: "C" }));
    window.history.replaceState(null, "", `/?${VIEW_URL_PARAM}=B`);
    const s = fakeServer(doc3());
    const h = await mount(s);
    expect(h.result.current.activeTabId).toBe("B");
  });
  row("active: then sessionStorage (per thread)", async () => {
    window.sessionStorage.setItem("wb.view.t-1", JSON.stringify({ active: "C" }));
    window.sessionStorage.setItem("wb.view.t-2", JSON.stringify({ active: "B" }));
    const s = fakeServer(doc3());
    const h = await mount(s);
    expect(h.result.current.activeTabId).toBe("C");
  });
  row("active: then the document's hint, the agent's tab, the first open tab", async () => {
    const s = fakeServer(doc3({ active_tab_id: "B" }));
    const h = await mount(s);
    expect(h.result.current.activeTabId).toBe("B");
    cleanup();
    window.sessionStorage.clear();
    const s2 = fakeServer(doc3({ active_tab_id: null, panel_active: {}, agent_tab_id: "C" }));
    const h2 = await mount(s2);
    expect(h2.result.current.activeTabId).toBe("C");
  });
  row("active: switching writes nothing and is remembered by this window", async () => {
    const s = fakeServer(doc3());
    const h = await mount(s);
    act(() => h.result.current.setActiveTabId("C"));
    await h.flushed(300);
    expect(s.state.requests).toHaveLength(0);
    expect(JSON.parse(window.sessionStorage.getItem("wb.view.t-1")!).active).toBe("C");
  });
  row("active: window A switching leaves window B alone", async () => {
    const s = fakeServer(doc3());
    s.install();
    const a = renderHook(() => useGraphDocSync("t-1"));
    const b = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(a.result.current.loading || b.result.current.loading).toBe(false));
    act(() => b.result.current.setActiveTabId("B"));
    act(() => a.result.current.setActiveTabId("C"));
    act(() => a.result.current.patchTab("C", { title: "c1" })); // and a content write from A
    await settle(300);
    expect(b.result.current.activeTabId).toBe("B");
    expect(a.result.current.activeTabId).toBe("C");
  });
  row("active: a new tab of this window becomes its active tab, not the document's", async () => {
    const s = fakeServer(doc3());
    const h = await mount(s);
    let id = "";
    act(() => { id = h.result.current.addTab({ title: "new" }); });
    await h.flushed(300);
    expect(h.result.current.activeTabId).toBe(id);
    expect(s.state.doc!.active_tab_id).toBe("A"); // the shared hint is not moved by a tab switch
    expect(s.patches()[0].body.ops).toMatchObject([{ op: "create_tab", tab: { tab_id: id } }]);
  });
});

describe("2.3 — the selection is the window's", () => {
  row("selection: not written, kept per window, shown on the tab", async () => {
    const s = fakeServer(mkDoc([mkTab("A", { steps: [{ step_id: "s1", tool: "t" }], selection: ["old"] })]));
    s.install();
    const a = renderHook(() => useGraphDocSync("t-1"));
    const b = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(a.result.current.loading || b.result.current.loading).toBe(false));
    act(() => a.result.current.patchTab("A", { selection: ["s1"] }));
    await settle(300);
    expect(s.state.requests).toHaveLength(0);
    expect(a.result.current.tabs[0].selection).toEqual(["s1"]);
    expect(b.result.current.tabs[0].selection).toEqual([]);
    expect(s.tab("A")?.selection).toEqual(["old"]); // the stored field is left as it is (read-only)
  });
  row("selection: an edit with a selection writes the content only", async () => {
    const s = fakeServer(doc3());
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { steps: [{ step_id: "n", tool: "t" }], selection: ["n"], positions: { n: { x: 1, y: 1 } } }));
    await h.flushed(300);
    const ops = s.patches()[0].body.ops;
    expect(ops).toHaveLength(1);
    expect(Object.keys(ops[0].fields).sort()).toEqual(["positions", "steps"]);
    expect(h.result.current.tabs[0].selection).toEqual(["n"]);
  });
});

describe("2.3 — the content is the document's", () => {
  row("shared: positions (graph group)", async () => {
    const s = fakeServer(doc3());
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { positions: { s: { x: 5, y: 6 } } }));
    await h.flushed(300);
    expect(s.tab("A")?.positions).toEqual({ s: { x: 5, y: 6 } });
  });
  row("shared: steps, edges, parameters, title, datasets, samples, closed mark", async () => {
    const s = fakeServer(doc3());
    const h = await mount(s);
    act(() => h.result.current.markEdited("A", "s", ["mz"]));
    act(() => h.result.current.patchTab("A", {
      steps: [{ step_id: "s", tool: "t", params: { mz: 1 } }], edges: [], raw_paths: ["/d/x.raw"],
      fasta_path: "/d/x.fasta", dataset_context: { k: "v" },
    } as never));
    act(() => h.result.current.renameTab("B", "named"));
    act(() => h.result.current.closeTab("C"));
    await h.flushed(400);
    expect(s.tab("A")).toMatchObject({ steps: [{ step_id: "s", params: { mz: 1 } }], raw_paths: ["/d/x.raw"], fasta_path: "/d/x.fasta", dataset_context: { k: "v" } });
    expect(s.tab("B")).toMatchObject({ title: "named", title_by: "user" });
    expect(s.tab("C")?.closed_at).toBeTruthy();
    const graphOp = s.patches().flatMap((p) => p.body.ops).find((o: { fields?: { steps?: unknown } }) => o.fields?.steps);
    expect(graphOp.edited_keys).toEqual({ A: { s: ["mz"] } });
  });
  row("shared: agent_tab_id is only a notice", async () => {
    const s = fakeServer(doc3());
    const h = await mount(s);
    s.write((d) => { d.tabs.push(mkTab("G", { origin: "agent" })); d.agent_tab_id = "G"; });
    await h.poll();
    expect(h.result.current.activeTabId).toBe("A");
    expect(h.result.current.agentNotice).toMatchObject({ tabId: "G" });
  });
});

describe("2.3a — the chat message carries the window's view", () => {
  const ajv = new Ajv2020({ strict: false });
  const schema = JSON.parse(readFileSync(resolve(__dirname, "../../generated/contracts/chat-message-window-hint.json"), "utf8"));
  const valid = ajv.compile(schema);

  row("hint: {panel, tab_id, selection} of the active tab of this window", async () => {
    const s = fakeServer(mkDoc([mkTab("A"), mkTab("B", { panel: "bottom-up", steps: [{ step_id: "s1", tool: "t" }] })]));
    const h = await mount(s);
    act(() => h.result.current.setActiveTabId("B"));
    act(() => h.result.current.patchTab("B", { selection: ["s1"] }));
    await settle(30);
    expect(currentHint("t-1")).toEqual({ panel: "bottom-up", tab_id: "B", selection: ["s1"] });
    const msg = withWorkbenchHint({ id: "m", type: "human" as const, content: "跑这个" }, "t-1");
    expect(msg.additional_kwargs).toEqual({ window_hint: { panel: "bottom-up", tab_id: "B", selection: ["s1"] } });
    expect(valid(msg)).toBe(true);
    expect(currentHint("t-other")).toBeNull();
  });
  row("hint: none from a window that shows no graph (old shape is valid too)", async () => {
    const msg = withWorkbenchHint({ id: "m", type: "human" as const, content: "x" }, "t-none");
    expect(msg).not.toHaveProperty("additional_kwargs");
    expect(valid(msg)).toBe(true);
    expect(valid({ type: "human", additional_kwargs: { window_hint: { panel: "x", tab_id: "", selection: [1] } } })).toBe(false);
  });
});

describe("table 2.3 is complete", () => {
  it("every row has a test", () => {
    expect(rows.size).toBe(13); // N10 (unsaved ops lost with the window) is a known limit, not a row with code
  });
});
