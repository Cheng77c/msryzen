// The inspector as a drawer over the canvas (workbench redesign): 复制此步 and
// the close button share its head, it covers the canvas's bottom edge instead
// of narrowing it, and the canvas is told how much it covers so the graph can
// be kept clear of it.
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { WorkbenchPanel } from "./WorkbenchPanel";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() } }));

vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    {
      steps,
      onNodeClick,
      revealInset,
    }: {
      steps: { step_id: string; tool: string }[];
      onNodeClick: (id: string) => void;
      revealInset?: number;
    },
    ref,
  ) {
    useImperativeHandle(ref, () => ({
      clientToLocal: (x: number, y: number) => ({ x, y }),
      fit: () => {},
      applyPositions: () => 0,
    }));
    return createElement(
      "div",
      { "data-testid": "canvas-stub", "data-reveal-inset": String(revealInset ?? 0) },
      steps.map((s) =>
        createElement(
          "div",
          { key: s.step_id, "data-testid": `wb-node-${s.step_id}`, onClick: () => onNodeClick(s.step_id) },
          s.tool,
        ),
      ),
    );
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

function tool(name: string): RegistryTool {
  return {
    name, label: `L:${name}`, summary: "", family: ["bottom-up", "convert"], version: "1",
    origin: "builtin", available: true, unavailable_reason: null, multi_parent: "single",
    inputs: [], outputs: [],
  };
}

function stubBackend() {
  let stored: GraphDocV3 = {
    schema_version: 3, active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [{
      tab_id: "t1", panel: "bottom-up", title: "Drawer", origin: "user",
      steps: [{ step_id: "A", tool: "msconvert" }, { step_id: "B", tool: "topfd" }],
      edges: [{ from: "A", to: "B" }], positions: {}, runs: [], selection: [],
      raw_paths: ["/data/x.raw"],
    } as GraphTab],
    updated_at: "u0",
  };
  let rev = 0;
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools\/([^?]+)/.test(url)) return { ok: false, status: 404, json: async () => ({}) } as Response;
    if (/\/api\/tools(\?|$)/.test(url)) {
      return ok({ rev: "r1", tools: [tool("msconvert"), tool("topfd")], invalid: [] });
    }
    if (url.includes("/graph-docs")) {
      if (init?.method === "PUT") {
        stored = { ...(JSON.parse(String(init.body)).doc as GraphDocV3), updated_at: `u${++rev}` };
        return ok({ ok: true, updated_at: stored.updated_at });
      }
      return ok({ doc: stored });
    }
    if (url.includes("/dag-tab-status")) return ok({ steps: {}, rev: "r1" });
    if (url.includes("/dag-tab-runs")) return ok({ runs: [] });
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  }));
  return { saved: () => stored };
}

beforeEach(() => {
  vi.unstubAllGlobals();
});

afterEach(() => {
  cleanup();
  resetToolRegistry();
  window.localStorage.removeItem("wb.inspector.height");
});

describe("WorkbenchPanel inspector drawer", () => {
  it("puts 复制此步 in the inspector's head, beside close, and no longer in the page header", async () => {
    stubBackend();
    const { container } = render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-B"));

    const inspector = await waitFor(() => {
      const el = container.querySelector<HTMLElement>(".bu-inspector");
      if (!el) throw new Error("no inspector yet");
      return el;
    });
    expect(within(inspector).getByRole("button", { name: "复制此步" })).toBeInTheDocument();
    expect(within(inspector).getByRole("button", { name: "关闭步骤详情" })).toBeInTheDocument();
    expect(within(inspector).getByRole("heading", { name: "L:topfd" })).toBeInTheDocument();
    const header = container.querySelector<HTMLElement>(".pipeline-header")!;
    expect(within(header).queryByRole("button", { name: "复制此步" })).toBeNull();
  });

  it("covers the canvas rather than narrowing it, and tells the canvas how much it covers", async () => {
    stubBackend();
    const { container } = render(<WorkbenchPanel threadId="t1" />);
    expect(await screen.findByTestId("canvas-stub")).toHaveAttribute("data-reveal-inset", "0");

    fireEvent.click(await screen.findByTestId("wb-node-A"));

    await waitFor(() => expect(container.querySelector(".bu-inspector--overlay")).not.toBeNull());
    expect(Number(screen.getByTestId("canvas-stub").dataset.revealInset)).toBeGreaterThan(0);
  });

  it("grows and shrinks from the keyboard on its top edge, and remembers the height", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-A"));

    const handle = await screen.findByRole("separator", { name: "调整步骤详情高度" });
    const before = Number(handle.getAttribute("aria-valuenow"));
    fireEvent.keyDown(handle, { key: "ArrowUp" });
    await waitFor(() => expect(Number(handle.getAttribute("aria-valuenow"))).toBe(before + 24));
    expect(Number(screen.getByTestId("canvas-stub").dataset.revealInset)).toBe(before + 24);
    expect(window.localStorage.getItem("wb.inspector.height")).toBe(String(before + 24));
    fireEvent.keyDown(handle, { key: "ArrowDown" });
    await waitFor(() => expect(Number(handle.getAttribute("aria-valuenow"))).toBe(before));
  });

  it("maximizes to fill the canvas and restores", async () => {
    stubBackend();
    const { container } = render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-A"));

    fireEvent.click(await screen.findByRole("button", { name: "最大化步骤详情" }));
    await waitFor(() => expect(container.querySelector(".bu-inspector--max")).not.toBeNull());
    // No drag handle on a drawer that already fills the canvas.
    expect(screen.queryByRole("separator")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "还原步骤详情高度" }));
    await waitFor(() => expect(container.querySelector(".bu-inspector--max")).toBeNull());
  });

  it("closes on its close button and on Esc, clearing the selection", async () => {
    const { saved } = stubBackend();
    const { container } = render(<WorkbenchPanel threadId="t1" />);

    fireEvent.click(await screen.findByTestId("wb-node-A"));
    fireEvent.click(await screen.findByRole("button", { name: "关闭步骤详情" }));
    await waitFor(() => expect(container.querySelector(".bu-inspector")).toBeNull());
    await waitFor(() => expect(saved().tabs[0].selection).toEqual([]));

    fireEvent.click(screen.getByTestId("wb-node-B"));
    await waitFor(() => expect(container.querySelector(".bu-inspector")).not.toBeNull());
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(container.querySelector(".bu-inspector")).toBeNull());
  });
});
