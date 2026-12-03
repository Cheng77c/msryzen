// The tool rail on the right of the workbench. The inspector drawer is drawn
// over the canvas's bottom edge, so it has to sit inside the canvas box — left
// of the rail — or opening it would cover the tools.
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { INSPECTOR_DEFAULT_H, WorkbenchPanel } from "./WorkbenchPanel";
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
  const doc: GraphDocV3 = {
    schema_version: 3, active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [{
      tab_id: "t1", panel: "bottom-up", title: "Rail", origin: "user",
      steps: [{ step_id: "A", tool: "msconvert" }], edges: [], positions: {},
      runs: [], selection: [], raw_paths: [],
    } as GraphTab],
    updated_at: "u0",
  };
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools\/([^?]+)/.test(url)) return { ok: false, status: 404, json: async () => ({}) } as Response;
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: [tool("msconvert")], invalid: [] });
    if (url.includes("/graph-docs")) {
      return init?.method === "PUT" ? ok({ ok: true, updated_at: "u1" }) : ok({ doc });
    }
    if (url.includes("/dag-tab-status")) return ok({ steps: {}, rev: "r1" });
    if (url.includes("/dag-tab-runs")) return ok({ runs: [] });
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  }));
}

beforeEach(() => {
  vi.unstubAllGlobals();
});

afterEach(() => {
  cleanup();
  resetToolRegistry();
});

describe("WorkbenchPanel tool rail", () => {
  it("renders the canvas first and the tool rail on its right", async () => {
    stubBackend();
    const { container } = render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:msconvert");

    const body = container.querySelector<HTMLElement>(".bu-body")!;
    const children = [...body.children];
    expect(children.map((el) => el.className.split(" ")[0])).toEqual(["bu-canvas", "bu-palette-rail"]);
    const rail = children[1];
    expect(rail).toHaveClass("bu-palette-rail--right");
    expect(rail).not.toHaveClass("bu-palette-rail--left");
    // The collapse control the browser suite drives stays on the rail.
    expect(within(rail as HTMLElement).getByRole("button", { name: "Collapse tools panel" })).toBeInTheDocument();
    expect(within(rail as HTMLElement).getByText("L:msconvert")).toBeInTheDocument();
  });

  it("opens the inspector drawer inside the canvas box, left of the rail, so the rail stays uncovered", async () => {
    stubBackend();
    const { container } = render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-A"));

    const drawer = await waitFor(() => {
      const el = container.querySelector<HTMLElement>(".bu-inspector--overlay");
      if (!el) throw new Error("no drawer yet");
      return el;
    });
    const canvas = container.querySelector<HTMLElement>(".bu-canvas")!;
    const rail = container.querySelector<HTMLElement>(".bu-palette-rail--right")!;
    // Positioned against the canvas (absolute, left/right/bottom: 0 of
    // .bu-canvas), which ends where the rail begins.
    expect(drawer.parentElement).toBe(canvas);
    expect(canvas.contains(rail)).toBe(false);
    expect(drawer.contains(rail)).toBe(false);
    expect(canvas.compareDocumentPosition(rail) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // The canvas is told the drawer's height; the rail is outside its box.
    expect(screen.getByTestId("canvas-stub")).toHaveAttribute("data-reveal-inset", String(INSPECTOR_DEFAULT_H));
    // Rail content is still reachable while the drawer is open.
    expect(within(rail).getByText("L:msconvert")).toBeInTheDocument();
  });

  it("keeps the rail on the right in fullscreen", async () => {
    stubBackend();
    const { container } = render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:msconvert");
    fireEvent.click(screen.getByRole("button", { name: "进入全屏" }));
    await waitFor(() => expect(container.querySelector(".bu-shell--fullscreen")).not.toBeNull());
    const body = container.querySelector<HTMLElement>(".bu-shell--fullscreen .bu-body")!;
    expect(body.lastElementChild).toHaveClass("bu-palette-rail--right");
  });
});
