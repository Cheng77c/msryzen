import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { resetToolRegistry } from "@/lib/tool-registry/registry";
import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import real from "@/lib/__fixtures__/dag-compare.real.json";
import { WorkbenchPanel } from "./WorkbenchPanel";
import { isMultiSelectClick } from "./lib/compareSel";

// The stub keeps the canvas's own routing rule: a modified click chooses, a plain one selects.
vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    { steps, onNodeClick, onNodeToggle, chosenSteps }: {
      steps: { step_id: string; tool: string }[];
      onNodeClick: (id: string) => void;
      onNodeToggle?: (id: string) => void;
      chosenSteps?: ReadonlySet<string>;
    },
    ref,
  ) {
    useImperativeHandle(ref, () => ({ clientToLocal: (x: number, y: number) => ({ x, y }), fit: () => {}, applyPositions: () => 0 }));
    return createElement("div", null, steps.map((s) =>
      createElement("button", {
        key: s.step_id, "data-testid": `wb-node-${s.step_id}`, "data-chosen": chosenSteps?.has(s.step_id) ? "1" : "0",
        onClick: (e: MouseEvent) => (onNodeToggle && isMultiSelectClick(e) ? onNodeToggle(s.step_id) : onNodeClick(s.step_id)),
      }, s.tool)));
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

const tab = (tab_id: string, extra: Partial<GraphTab> = {}): GraphTab => ({
  tab_id, panel: "bottom-up", title: `Tab ${tab_id}`, origin: "user",
  steps: [
    { step_id: "s1", tool: "toppic" }, { step_id: "s2", tool: "toppic" },
    { step_id: "s3", tool: "topfd" }, { step_id: "s4", tool: "toppic" },
  ],
  edges: [], positions: {}, runs: [], selection: [], raw_paths: [], ...extra,
});

const writes: { method: string; url: string; body: string }[] = [];
function backend(over: { s2Shards?: boolean } = {}) {
  const doc: GraphDocV3 = {
    schema_version: 3, active_tab_id: "tab_a", panel_active: { "top-down": null, "bottom-up": "tab_a" },
    tabs: [tab("tab_a"), tab("tab_b")], updated_at: "u0",
  };
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  const f = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (init?.method && init.method !== "GET") writes.push({ method: init.method, url, body: String(init.body ?? "") });
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: [], invalid: [] });
    if (init?.method === "PUT" && url.includes("/graph-docs")) return ok({ ok: true, version: 2, updated_at: "u1" });
    if (url.includes("/graph-docs")) return ok({ doc });
    if (url.includes("/api/dag-compare")) return ok(real);
    if (url.includes("/dag-tab-status") && url.includes("tab_id=tab_a")) {
      const steps: Record<string, unknown> = {
        s1: { node_id: "n1", status: "COMPLETED", output_files: [] },
        s3: { node_id: "n3", status: "COMPLETED", output_files: [] },
      };
      if (over.s2Shards) {
        steps["s2[x]"] = { node_id: "n2x", status: "COMPLETED", output_files: [] };
        steps["s2[y]"] = { node_id: "n2y", status: "COMPLETED", output_files: [] };
      } else {
        steps.s2 = { node_id: "n2", status: "COMPLETED", output_files: [] };
      }
      return ok({ steps, run: null });
    }
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", f);
  return f;
}
const compareCalls = (f: ReturnType<typeof backend>) =>
  f.mock.calls.map((c) => String(c[0])).filter((u) => u.includes("/api/dag-compare"));
const choose = (id: string) => fireEvent.click(screen.getByTestId(`wb-node-${id}`), { ctrlKey: true });
const statusLoaded = () => new Promise((r) => setTimeout(r, 700));

afterEach(() => {
  writes.length = 0;
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("WorkbenchPanel: comparing nodes chosen on the canvas (D1b)", () => {
  it("a modified click chooses a node and a plain click still selects it", async () => {
    backend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-s1");
    fireEvent.click(screen.getByTestId("wb-node-s1"));
    expect(screen.queryByTestId("wb-node-compare-bar")).toBeNull();
    choose("s1");
    expect(screen.getByTestId("wb-node-s1").getAttribute("data-chosen")).toBe("1");
    expect(screen.getByTestId("wb-node-compare-bar")).toBeTruthy();
    choose("s1");
    await waitFor(() => expect(screen.queryByTestId("wb-node-compare-bar")).toBeNull());
  });

  it("two same-tool nodes open the comparison by node_ids, once, without asking for a file", async () => {
    const f = backend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-s1");
    await statusLoaded();
    choose("s1");
    expect((screen.getByTestId("wb-node-compare-open") as HTMLButtonElement).disabled).toBe(true);
    choose("s2");
    expect(compareCalls(f)).toHaveLength(0);                 // choosing asks for nothing
    fireEvent.click(screen.getByTestId("wb-node-compare-open"));
    await screen.findByTestId("compare-metrics");
    const calls = compareCalls(f);
    expect(calls).toHaveLength(1);
    const q = new URL(calls[0], "http://x").searchParams;
    expect(q.get("node_ids")).toBe("n1,n2");
    expect(q.has("tab_ids")).toBe(false);
    expect(q.get("baseline")).toBe("n1");
    expect(q.get("thread_id")).toBe("t1");
    expect(q.get("write")).toBe("false");
    // a node has no run record of its own: the page says nothing about runs and names itself a node comparison
    expect(document.querySelectorAll('[data-testid^="compare-run-"]')).toHaveLength(0);
    expect(screen.getByTestId("compare-pane").textContent).toContain("节点对比");
  });

  it("nodes of two tools, a node without a run and a sharded node are refused with the reason", async () => {
    backend({ s2Shards: true });
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-s1");
    await statusLoaded();
    const open = () => screen.getByTestId("wb-node-compare-open") as HTMLButtonElement;
    choose("s1"); choose("s3");
    expect(open().disabled).toBe(true);
    expect(screen.getByTestId("wb-node-compare-why").textContent).toBe("只能对比同一工具的节点");
    choose("s3"); choose("s4");
    expect(open().disabled).toBe(true);
    expect(screen.getByTestId("wb-node-compare-why").textContent).toBe("所选节点中有尚无运行的节点");
    choose("s4"); choose("s2");
    expect(open().disabled).toBe(true);
    expect(screen.getByTestId("wb-node-compare-why").textContent).toContain("按多份输入拆分运行");
  });

  it("choosing, opening, rebasing and clearing write nothing to the graph document", async () => {
    const f = backend();
    render(<WorkbenchPanel threadId="t-nowrite" />);
    await screen.findByTestId("wb-node-s1");
    await statusLoaded();
    await new Promise((r) => setTimeout(r, 1500));          // let the load's own writes settle
    const before = writes.length;
    choose("s1"); choose("s2");
    fireEvent.click(screen.getByTestId("wb-node-compare-open"));
    await screen.findByTestId("compare-metrics");
    fireEvent.change(screen.getByTestId("compare-baseline"), { target: { value: "n2" } });
    await waitFor(() => expect(compareCalls(f)).toHaveLength(2));
    expect(new URL(compareCalls(f)[1], "http://x").searchParams.get("baseline")).toBe("n2");
    fireEvent.click(screen.getByTestId("wb-node-compare-clear"));
    await waitFor(() => expect(screen.queryByTestId("compare-pane")).toBeNull());
    await new Promise((r) => setTimeout(r, 500));
    // Nothing written after the actions differs from what was written before them.
    const norm = (b: string) => b.replace(/"updated_at":"[^"]*"/g, "").replace(/"base_version":\d+/g, "");
    const mine = (ws: typeof writes) => ws.filter((w) => w.body.includes('"thread_id":"t-nowrite"')).map((w) => norm(w.body));
    const seen = new Set(mine(writes.slice(0, before)));
    expect(seen.size).toBeGreaterThan(0);
    expect(mine(writes.slice(before)).filter((b) => !seen.has(b))).toEqual([]);
    // a retry left by an earlier test's unmounted panel is under its own thread id
    expect(writes.filter((w) => w.body.includes('"thread_id":"t-nowrite"')).map((w) => w.body).join("")).not.toMatch(/compare|chosen/i);
  }, 20_000);

  it("clearing the choice closes a node comparison and removes the bar", async () => {
    backend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-s1");
    await statusLoaded();
    choose("s1"); choose("s2");
    fireEvent.click(screen.getByTestId("wb-node-compare-open"));
    await screen.findByTestId("compare-pane");
    fireEvent.click(screen.getByTestId("wb-node-compare-clear"));
    await waitFor(() => expect(screen.queryByTestId("compare-pane")).toBeNull());
    expect(screen.queryByTestId("wb-node-compare-bar")).toBeNull();
  });
});
