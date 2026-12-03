import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { resetToolRegistry } from "@/lib/tool-registry/registry";
import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import real from "@/lib/__fixtures__/dag-compare.real.json";
import { WorkbenchPanel } from "./WorkbenchPanel";
import { isMultiSelectClick } from "./lib/compareSel";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";

const jobsSignalState = vi.hoisted(() => ({ value: 0 }));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({ jobsSignal: jobsSignalState.value, goalSignal: 0 }),
}));
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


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

const ids = (n: number) => Array.from({ length: n }, (_, i) => `s${i + 1}`);
const mkTab = (stepIds: string[]): GraphTab => ({
  tab_id: "tab_a", panel: "bottom-up", title: "Tab tab_a", origin: "user",
  steps: stepIds.map((s) => ({ step_id: s, tool: "toppic" })),
  edges: [], positions: {}, runs: [], selection: [], raw_paths: [],
});
const mkDoc = (stepIds: string[], updated_at: string): GraphDocV3 => ({
  schema_version: 3, active_tab_id: "tab_a", panel_active: { "top-down": null, "bottom-up": "tab_a" },
  tabs: [mkTab(stepIds)], updated_at,
});

type S = { stepIds: string[]; nodeOf: Record<string, string>; doc: GraphDocV3; version: number };
function backend(n = 3): S {
  const st: S = { stepIds: ids(n), nodeOf: {}, doc: mkDoc(ids(n), "u0"), version: 1 };
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: [], invalid: [] });
    if (init?.method === "PUT" && url.includes("/graph-docs")) return ok({ ok: true, version: 2, updated_at: "u1" });
    if (url.includes("/graph-docs")) return ok({ doc: st.doc, version: st.version });
    if (url.includes("/api/dag-compare")) return ok(real);
    if (url.includes("/dag-tab-status") && url.includes("tab_id=tab_a")) {
      const steps: Record<string, unknown> = {};
      for (const s of st.stepIds) steps[s] = { node_id: st.nodeOf[s] ?? `n_${s}`, status: "COMPLETED", output_files: [] };
      return ok({ steps, run: null });
    }
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  }));
  return st;
}
const choose = (id: string) => fireEvent.click(screen.getByTestId(`wb-node-${id}`), { ctrlKey: true });
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const loaded = () => sleep(900);

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
  window.localStorage.clear();
  jobsSignalState.value = 0;
});

describe("D1b fix 1: a node comparison whose nodes are gone is closed", () => {
  it("E1: a chosen step is run again, the page closes, the bar stays and opens the new run", async () => {
    const st = backend();
    const view = render(<WorkbenchPanel threadId="f1" />);
    await screen.findByTestId("wb-node-s1");
    await loaded();
    choose("s1"); choose("s2");
    fireEvent.click(screen.getByTestId("wb-node-compare-open"));
    await screen.findByTestId("compare-metrics");
    st.nodeOf.s1 = "n_s1_again";
    jobsSignalState.value += 1;
    view.rerender(<WorkbenchPanel threadId="f1" />);
    await waitFor(() => expect(screen.queryByTestId("compare-pane")).toBeNull(), { timeout: 6000 });
    expect(screen.getByTestId("wb-node-compare-bar").textContent).toContain("已选 2 个节点");
    fireEvent.click(screen.getByTestId("wb-node-compare-open"));
    await screen.findByTestId("compare-pane");
  }, 30_000);

  it("E3: the agent removes a chosen step, the page closes and the bar counts one", async () => {
    const st = backend();
    render(<WorkbenchPanel threadId="f3" />);
    await screen.findByTestId("wb-node-s1");
    await loaded();
    choose("s1"); choose("s2");
    fireEvent.click(screen.getByTestId("wb-node-compare-open"));
    await screen.findByTestId("compare-metrics");
    await sleep(2500);
    st.stepIds = ["s1", "s3"];
    st.doc = mkDoc(st.stepIds, "u9");
    st.version = 9;
    await waitFor(() => expect(screen.queryByTestId("wb-node-s2")).toBeNull(), { timeout: 8000 });
    await waitFor(() => expect(screen.queryByTestId("compare-pane")).toBeNull(), { timeout: 5000 });
    expect(screen.getByTestId("wb-node-compare-bar").textContent).toContain("已选 1 个节点");
  }, 40_000);
});

describe("D1b fix 2: the bar sits in the header, in the document flow", () => {
  it("is inside .pipeline-header__left and not inside the canvas", async () => {
    backend();
    render(<WorkbenchPanel threadId="f2" />);
    await screen.findByTestId("wb-node-s1");
    choose("s1");
    const bar = screen.getByTestId("wb-node-compare-bar");
    expect(bar.closest(".pipeline-header__left")).not.toBeNull();
    expect(bar.closest('[data-testid="wb-canvas"]')).toBeNull();
  });

  it("the stylesheet gives it no absolute position", () => {
    const css = readFileSync(join(__dirname, "inspector/compare.css"), "utf8");
    const rule = /\.wb-nodecmp\s*\{([^}]*)\}/.exec(css);
    expect(rule).not.toBeNull();
    expect(rule![1]).not.toMatch(/position\s*:\s*absolute/);
  });
});

describe("D1b fix 3: copy", () => {
  it("English plural, a group label that is not the button's text, and a notice for the seventh node", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    backend(7);
    render(<LangProvider><WorkbenchPanel threadId="f4" /></LangProvider>);
    await screen.findByTestId("wb-node-s1");
    choose("s1");
    const bar = screen.getByTestId("wb-node-compare-bar");
    expect(bar.querySelector("span")?.textContent).toBe("1 node chosen");
    choose("s2");
    expect(bar.querySelector("span")?.textContent).toBe("2 nodes chosen");
    expect(bar.getAttribute("aria-label")).not.toBe(screen.getByTestId("wb-node-compare-open").textContent);
    for (const s of ["s3", "s4", "s5", "s6"]) choose(s);
    expect(screen.queryByTestId("wb-node-compare-max")).toBeNull();
    choose("s7");
    expect(screen.getByTestId("wb-node-compare-max").textContent).toBe("At most 6 nodes can be compared");
    expect(screen.getByTestId("wb-node-s7").getAttribute("data-chosen")).toBe("0");
    choose("s6");                                          // releasing one clears the notice
    expect(screen.queryByTestId("wb-node-compare-max")).toBeNull();
  });
});

describe("D1b fix 4: the node's own header can add it to the comparison", () => {
  it("a button adds and removes the selected node, and the help line names the modifiers", async () => {
    backend();
    render(<WorkbenchPanel threadId="f5" />);
    fireEvent.click(await screen.findByTestId("wb-node-s1"));
    const btn = await screen.findByTestId("wb-node-compare-toggle");
    expect(btn.tagName).toBe("BUTTON");
    expect(btn.textContent).toBe("加入对比");
    fireEvent.click(btn);
    expect(screen.getByTestId("wb-node-s1").getAttribute("data-chosen")).toBe("1");
    expect(screen.getByTestId("wb-node-compare-toggle").textContent).toBe("移出对比");
    expect(screen.getByTestId("wb-node-compare-help").textContent).toMatch(/Ctrl.*⌘.*Shift/);
    fireEvent.click(screen.getByTestId("wb-node-compare-toggle"));
    expect(screen.getByTestId("wb-node-s1").getAttribute("data-chosen")).toBe("0");
  });
});

describe("D1b fix 5: a Shift click does not select text on the canvas", () => {
  it("the stylesheet sets user-select none on .x6-graph", () => {
    const css = readFileSync(join(__dirname, "inspector/compare.css"), "utf8");
    expect(css).toMatch(/\.x6-graph\s*\{[^}]*user-select\s*:\s*none/);
  });
});
