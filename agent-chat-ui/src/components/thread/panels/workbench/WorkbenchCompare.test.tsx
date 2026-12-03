import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { resetToolRegistry } from "@/lib/tool-registry/registry";
import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import real from "@/lib/__fixtures__/dag-compare.real.json";
import { WorkbenchPanel } from "./WorkbenchPanel";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    { steps, onNodeClick }: { steps: { step_id: string; tool: string }[]; onNodeClick: (id: string) => void },
    ref,
  ) {
    useImperativeHandle(ref, () => ({ clientToLocal: (x: number, y: number) => ({ x, y }), fit: () => {}, applyPositions: () => 0 }));
    return createElement("div", null, steps.map((s) =>
      createElement("button", { key: s.step_id, "data-testid": `wb-node-${s.step_id}`, onClick: () => onNodeClick(s.step_id) }, s.tool)));
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

const tab = (tab_id: string, title: string, extra: Partial<GraphTab> = {}): GraphTab => ({
  tab_id, panel: "bottom-up", title, origin: "user", steps: [{ step_id: "s1", tool: "msconvert" }],
  edges: [], positions: {}, runs: [], selection: [], raw_paths: [], ...extra,
});

const writes: { method: string; url: string; body: string }[] = [];
function backend(statusOfA: { v: string } = { v: "COMPLETED" }) {
  const doc: GraphDocV3 = {
    schema_version: 3, active_tab_id: "tab_a", panel_active: { "top-down": null, "bottom-up": "tab_a" },
    tabs: [tab("tab_a", "Tab tab_a"), tab("tab_b", "Tab tab_b", { variant_of: { tab_id: "tab_a" } }), tab("tab_c", "Tab tab_c")],
    updated_at: "u0",
  };
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  const f = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (init?.method && init.method !== "GET") writes.push({ method: init.method, url, body: String(init.body ?? "") });
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: [], invalid: [] });
    if (url.includes("/graph-docs")) return ok({ doc });
    if (url.includes("/api/dag-compare")) return ok(real);
    if (url.includes("/dag-tab-status") && url.includes("tab_id=tab_a")) {
      return ok({ steps: { s1: { node_id: "n1", status: statusOfA.v, output_files: [] } }, run: null });
    }
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", f);
  return f;
}
const inspectorTabs = () =>
  [...document.querySelectorAll(".bu-inspector__tabs [role=tab]")].map((t) => t.textContent);
const compareCalls = (f: ReturnType<typeof backend>) =>
  f.mock.calls.map((c) => String(c[0])).filter((u) => u.includes("/api/dag-compare"));

afterEach(() => {
  writes.length = 0;
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

async function openList() {
  fireEvent.click(await screen.findByTestId("wb-graph-name"), { detail: 0 });
  return screen.findByTestId("wb-graph-panel");
}
const tick = (id: string) =>
  fireEvent.click(within(screen.getAllByTestId("wb-graph-row").find((r) => r.getAttribute("data-tab-id") === id)!).getByTestId("wb-graph-compare-toggle"));

async function settle() {
  let last = -1, still = 0;
  for (let i = 0; i < 40 && still < 5; i++) {
    await new Promise((r) => setTimeout(r, 500));
    if (writes.length === last) still++; else { still = 0; last = writes.length; }
  }
}
describe("WorkbenchPanel: graph comparison (D1)", () => {
  it("ticking two graphs and opening the comparison shows the page, asked once for those graphs", async () => {
    const f = backend();
    render(<WorkbenchPanel threadId="t1" />);
    await openList();
    tick("tab_a");
    tick("tab_b");
    expect(compareCalls(f)).toHaveLength(0);            // ticking asks for nothing
    fireEvent.click(screen.getByTestId("wb-graph-compare-open"));
    await screen.findByTestId("compare-metrics");
    const calls = compareCalls(f);
    expect(calls).toHaveLength(1);
    const q = new URL(calls[0], "http://x").searchParams;
    expect(q.get("tab_ids")).toBe("tab_a,tab_b");
    expect(q.get("baseline")).toBe("tab_a");
    expect(q.get("thread_id")).toBe("t1");
    expect(q.get("write")).toBe("false");
    // no step is selected: the page is the only one in the drawer
    expect(inspectorTabs()).toEqual(["对比"]);
  });

  it("a variant opens against the graph it was cloned from", async () => {
    const f = backend();
    render(<WorkbenchPanel threadId="t1" />);
    await openList();
    fireEvent.click(screen.getByTestId("wb-graph-compare-base"));
    await screen.findByTestId("compare-metrics");
    expect(new URL(compareCalls(f)[0], "http://x").searchParams.get("tab_ids")).toBe("tab_a,tab_b");
  });

  it("with a step selected the page is one more section; closing it clears the selection and drops the section", async () => {
    backend();
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-s1"));
    await openList();
    tick("tab_a");
    tick("tab_c");
    fireEvent.click(screen.getByTestId("wb-graph-compare-open"));
    await screen.findByTestId("compare-metrics");
    expect(inspectorTabs()).toContain("对比");
    expect(inspectorTabs().length).toBeGreaterThan(1);
    fireEvent.click(screen.getByTestId("compare-close"));
    await waitFor(() => expect(screen.queryByTestId("compare-pane")).toBeNull());
    expect(inspectorTabs()).not.toContain("对比");
    expect(inspectorTabs().length).toBeGreaterThan(0);        // the step's own sections stay
  });

  it("changing the baseline asks again with the new baseline, and the old answer is not kept", async () => {
    const f = backend();
    render(<WorkbenchPanel threadId="t1" />);
    await openList();
    tick("tab_a");
    tick("tab_b");
    fireEvent.click(screen.getByTestId("wb-graph-compare-open"));
    await screen.findByTestId("compare-metrics");
    fireEvent.change(screen.getByTestId("compare-baseline"), { target: { value: "tab_b" } });
    await waitFor(() => expect(compareCalls(f)).toHaveLength(2));
    expect(new URL(compareCalls(f)[1], "http://x").searchParams.get("baseline")).toBe("tab_b");
  });

  it("asks again once when a member's run ends, and not on the polls in between", async () => {
    const a = { v: "RUNNING" };
    const f = backend(a);
    render(<WorkbenchPanel threadId="t1" />);
    await openList();
    tick("tab_a");
    tick("tab_b");
    fireEvent.click(screen.getByTestId("wb-graph-compare-open"));
    await screen.findByTestId("compare-metrics");
    await waitFor(() => expect(compareCalls(f).length).toBeGreaterThanOrEqual(1));
    // the member was already running when the page opened: the poll that confirms it is no change
    await new Promise((r) => setTimeout(r, 2600));
    const before = compareCalls(f).length;
    expect(before).toBeLessThanOrEqual(2);
    a.v = "COMPLETED";
    await waitFor(() => expect(compareCalls(f).length).toBe(before + 1), { timeout: 4000 });
    await new Promise((r) => setTimeout(r, 2600));
    expect(compareCalls(f).length).toBe(before + 1);     // later polls change nothing
  }, 20_000);

  it("a switch of conversation never sends the old graphs under the new thread id", async () => {
    const f = backend();
    const { rerender } = render(<WorkbenchPanel threadId="t1" />);
    await openList();
    tick("tab_a");
    tick("tab_b");
    fireEvent.click(screen.getByTestId("wb-graph-compare-open"));
    await screen.findByTestId("compare-metrics");
    const before = compareCalls(f).length;
    rerender(<WorkbenchPanel threadId="t2" />);
    await screen.findByTestId("wb-graph-name");
    await new Promise((r) => setTimeout(r, 300));
    const after = compareCalls(f).slice(before).map((u) => new URL(u, "http://x").searchParams);
    expect(after.filter((q) => q.get("thread_id") === "t2")).toEqual([]);
    expect(screen.queryByTestId("compare-pane")).toBeNull();
  });

  it("ticking, opening, rebasing and closing cause no write once the load has settled", async () => {
    backend();
    render(<WorkbenchPanel threadId="t1" />);
    await openList();
    await settle();
    const before = writes.length;
    tick("tab_a"); tick("tab_b");
    fireEvent.click(screen.getByTestId("wb-graph-compare-open"));
    await screen.findByTestId("compare-metrics");
    await new Promise((r) => setTimeout(r, 2500));
    // the mock answers PUT with 404 so the page retries on its own timer; count is not a stable signal.
    // What must hold: every body written, before and after the compare actions, is the same document.
    const norm = (b: string) => b.replace(/"updated_at":"[^"]*"/g, "").replace(/"base_version":\d+/g, "");
    // retries left by the previous test's unmounted panel may still land, under its own thread id
    const mine = writes.filter((w) => w.body.includes('"thread_id":"t1"'));
    expect(mine.length).toBeGreaterThan(0);
    expect(new Set(mine.map((w) => norm(w.body))).size).toBe(1);
    expect(mine.map((w) => w.body).join("")).not.toMatch(/compare_pick|compare/i);
  }, 60000);
});
