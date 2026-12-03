// The header's run overview (counts per run state, a click selects a step in
// that state) and the empty canvas's way in (templates / the tool search).
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { WorkbenchPanel } from "./WorkbenchPanel";

vi.mock("sonner", () => ({
  toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn(), warning: vi.fn(), dismiss: vi.fn() }),
}));

// The canvas only has to list the steps and say which one is selected.
vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    { steps, selectedStepId }: { steps: { step_id: string }[]; selectedStepId: string | null },
    ref,
  ) {
    useImperativeHandle(ref, () => ({
      clientToLocal: (x: number, y: number) => ({ x, y }),
      fit: () => {},
      applyPositions: () => 0,
    }));
    return createElement(
      "div",
      { "data-testid": "canvas-stub", "data-selected": selectedStepId ?? "" },
      steps.map((s) => createElement("div", { key: s.step_id, "data-testid": `wb-node-${s.step_id}` })),
    );
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

function tool(name: string): RegistryTool {
  return {
    name, label: `L:${name}`, summary: `about ${name}`, family: ["bottom-up", "convert"], version: "1",
    origin: "builtin", available: true, unavailable_reason: null,
    multi_parent: "single", inputs: [], outputs: [],
  };
}
const TOOLS = [tool("msconvert")];

function docWith(stepIds: string[]): GraphDocV3 {
  const tab: GraphTab = {
    tab_id: "t1", panel: "bottom-up", title: "G", origin: "user",
    steps: stepIds.map((id) => ({ step_id: id, tool: "msconvert" })),
    edges: [], positions: Object.fromEntries(stepIds.map((id, i) => [id, { x: i * 300, y: 0 }])),
    runs: [], selection: [], raw_paths: ["/data/x.raw"],
  };
  return {
    schema_version: 3, active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [tab], updated_at: "u0",
  };
}

function stubBackend(stepIds: string[], status: Record<string, string> = {}) {
  let stored = docWith(stepIds);
  let rev = 0;
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: TOOLS, invalid: [] });
      if (url.includes("/graph-docs")) {
        if (init?.method === "PUT") {
          stored = { ...(JSON.parse(String(init.body)).doc as GraphDocV3), updated_at: `u${++rev}` };
          return ok({ ok: true, updated_at: stored.updated_at });
        }
        return ok({ doc: stored });
      }
      if (url.includes("/dag-tab-status")) {
        return ok({
          steps: Object.fromEntries(
            Object.entries(status).map(([id, s]) => [
              id,
              { node_id: `n-${id}`, status: s, output_files: [], resolved_inputs: [] },
            ]),
          ),
          rev: "r1",
        });
      }
      if (url.includes("/api/nodes")) return ok({ nodes: [] });
      if (url.includes("/api/templates")) return ok({ templates: [] });
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    }),
  );
}

describe("WorkbenchPanel run overview", () => {
  beforeEach(() => vi.unstubAllGlobals());
  afterEach(() => {
    cleanup();
    resetToolRegistry();
  });

  it("stays out of the header while no step has run", async () => {
    stubBackend(["A", "B"]);
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-A");
    // Give the status poll a chance to answer before judging.
    await screen.findByTestId("wb-readiness");
    expect(screen.queryByTestId("wb-overview")).toBeNull();
  });

  it("counts the canvas's steps by run state, with a spoken summary", async () => {
    stubBackend(["A", "B", "C", "D", "E"], {
      A: "COMPLETED", B: "FAILED", C: "RUNNING", D: "COMPLETED",
    });
    render(<WorkbenchPanel threadId="t1" />);
    const overview = await screen.findByTestId("wb-overview");
    expect(within(overview).getByTestId("wb-overview-done")).toHaveTextContent("2 完成");
    expect(within(overview).getByTestId("wb-overview-running")).toHaveTextContent("1 运行中");
    expect(within(overview).getByTestId("wb-overview-failed")).toHaveTextContent("1 失败");
    expect(within(overview).getByTestId("wb-overview-idle")).toHaveTextContent("1 未运行");
    expect(within(overview).queryByTestId("wb-overview-cancelled")).toBeNull();
    expect(within(overview).getByRole("status")).toHaveTextContent(
      "运行总览：2 完成，1 运行中，1 失败，1 未运行",
    );
  });

  it("selects the first step in a state, then the next one on a second click", async () => {
    stubBackend(["A", "B", "C", "D"], { A: "FAILED", B: "COMPLETED", C: "FAILED" });
    render(<WorkbenchPanel threadId="t1" />);
    const failed = await screen.findByTestId("wb-overview-failed");

    fireEvent.click(failed);
    await waitFor(() => expect(screen.getByTestId("canvas-stub")).toHaveAttribute("data-selected", "A"));
    fireEvent.click(screen.getByTestId("wb-overview-failed"));
    await waitFor(() => expect(screen.getByTestId("canvas-stub")).toHaveAttribute("data-selected", "C"));
    fireEvent.click(screen.getByTestId("wb-overview-idle"));
    await waitFor(() => expect(screen.getByTestId("canvas-stub")).toHaveAttribute("data-selected", "D"));
  });
});

describe("WorkbenchPanel empty canvas", () => {
  beforeEach(() => vi.unstubAllGlobals());
  afterEach(() => {
    cleanup();
    resetToolRegistry();
  });

  it("says how to start and goes to the templates", async () => {
    stubBackend([]);
    render(<WorkbenchPanel threadId="t1" />);
    const empty = await screen.findByTestId("wb-canvas-empty");
    expect(empty).toHaveTextContent("从右侧工具面板拖入工具，或使用模板开始。");

    fireEvent.click(within(empty).getByRole("button", { name: "浏览模板" }));
    expect(screen.getByRole("button", { name: "模板" })).toHaveAttribute("aria-pressed", "true");
  });

  it("opens a collapsed tool rail on its tool tab and puts the cursor in the search", async () => {
    stubBackend([]);
    render(<WorkbenchPanel threadId="t1" />);
    const empty = await screen.findByTestId("wb-canvas-empty");
    fireEvent.click(within(empty).getByRole("button", { name: "浏览模板" }));
    fireEvent.click(screen.getByRole("button", { name: "Collapse tools panel" }));
    expect(screen.queryByTestId("wb-tool-search")).toBeNull();

    fireEvent.click(within(empty).getByRole("button", { name: "添加第一个工具" }));
    await waitFor(() => expect(screen.getByTestId("wb-tool-search")).toHaveFocus());
    expect(screen.getByRole("button", { name: "工具" })).toHaveAttribute("aria-pressed", "true");
  });

  it("is not shown once the graph has a step", async () => {
    stubBackend(["A"]);
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-A");
    expect(screen.queryByTestId("wb-canvas-empty")).toBeNull();
  });
});
