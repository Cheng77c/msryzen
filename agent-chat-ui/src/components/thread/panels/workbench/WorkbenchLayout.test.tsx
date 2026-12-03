// The two canvas affordances the workbench was missing, both kept by design
// §12.2: auto-layout (the canvas's Reset-layout button reached
// `onResetLayout?.()` with nothing behind it, so clicking it moved nothing)
// and fullscreen (absent entirely — the side panel is ~700 px wide, which
// cannot hold a chain more than two or three steps deep, and a node parked
// off-canvas has no reachable ports).
//
// jsdom has no layout, so "the chain fits" is pinned here as the two things
// that produce it — one layer per step, left to right, and a shell that goes
// full-viewport — while the end-to-end check that a six-deep DAG can actually
// be wired up (S05, 8/8 edges) lives in the browser suite.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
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


vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

// vi.mock is hoisted above the imports, so the factory cannot close over a
// plain top-level const — vi.hoisted gives it something that exists by then.
const spy = vi.hoisted(() => ({
  applied: [] as Record<string, { x: number; y: number }>[],
  fits: 0,
}));

// The stub records the imperative calls the panel is supposed to make and
// exposes `onResetLayout` as a button, which is how the real canvas offers it.
vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    {
      steps,
      onResetLayout,
    }: {
      steps: { step_id: string; tool: string }[];
      onResetLayout?: () => void;
    },
    ref,
  ) {
    useImperativeHandle(ref, () => ({
      clientToLocal: (x: number, y: number) => ({ x, y }),
      fit: () => {
        spy.fits += 1;
      },
      applyPositions: (p: Record<string, { x: number; y: number }>) => {
        spy.applied.push(p);
        return Object.keys(p).length;
      },
    }));
    return createElement("div", null, [
      createElement("button", {
        key: "reset",
        "aria-label": "Reset layout",
        onClick: () => onResetLayout?.(),
      }),
      ...steps.map((s) =>
        createElement(
          "div",
          { key: s.step_id, "data-testid": `wb-node-${s.step_id}` },
          s.tool,
        ),
      ),
    ]);
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

function tool(name: string): RegistryTool {
  return {
    name, label: `L:${name}`, summary: `about ${name}`, family: ["bottom-up"],
    version: "1", origin: "builtin", available: true, unavailable_reason: null,
    multi_parent: "single", inputs: [], outputs: [],
  };
}

/** Six steps in one line — deeper than the side panel is wide. */
const CHAIN = ["A", "B", "C", "D", "E", "F"];
const TOOLS = [tool("msconvert")];

function chainDoc(): GraphDocV3 {
  const tab: GraphTab = {
    tab_id: "t1", panel: "bottom-up", title: "Deep chain", origin: "user",
    steps: CHAIN.map((id) => ({ step_id: id, tool: "msconvert" })),
    edges: CHAIN.slice(1).map((to, i) => ({ from: CHAIN[i], to })),
    // Every step stamped at the same spot: nothing is laid out yet.
    positions: Object.fromEntries(CHAIN.map((id) => [id, { x: 0, y: 0 }])),
    runs: [], selection: [], raw_paths: [],
  };
  return {
    schema_version: 3,
    active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [tab],
    updated_at: "u0",
  };
}

function stubBackend() {
  let stored = chainDoc();
  let rev = 0;
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: TOOLS, invalid: [] });
    if (url.includes("/graph-docs")) {
      if (init?.method === "PUT") {
        stored = {
          ...(JSON.parse(String(init.body)).doc as GraphDocV3),
          updated_at: `u${++rev}`,
        };
        return ok({ ok: true, updated_at: stored.updated_at });
      }
      return ok({ doc: stored });
    }
    if (url.includes("/dag-tab-status")) return ok({ steps: {}, rev: "r1" });
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return { saved: () => stored };
}

const ready = () => screen.findByTestId("wb-node-A");

describe("WorkbenchPanel canvas layout", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    spy.applied.length = 0;
    spy.fits = 0;
  });

  afterEach(() => {
    cleanup();
    resetToolRegistry();
    vi.unstubAllGlobals();
  });

  it("auto-layout moves the steps into one layer each and persists them", async () => {
    const { saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    // Precondition: the stored layout is degenerate — everything at x=0.
    expect(new Set(CHAIN.map((id) => saved().tabs[0].positions![id].x)).size).toBe(1);

    fireEvent.click(screen.getByRole("button", { name: "Reset layout" }));

    // Applied to the graph imperatively, so edges re-route without waiting.
    await waitFor(() => expect(spy.applied.length).toBeGreaterThan(0));
    const pos = spy.applied[spy.applied.length - 1];
    const xs = CHAIN.map((id) => pos[id].x);
    expect(xs).toEqual([...xs].sort((a, b) => a - b)); // left to right
    expect(new Set(xs).size).toBe(CHAIN.length); // one layer per step

    // …and persisted, so the arrangement survives a reload.
    await waitFor(() => expect(saved().tabs[0].positions).toMatchObject(pos));
  });

  it("fullscreen takes the shell full-viewport, re-fits, and Esc leaves it", async () => {
    stubBackend();
    const { container } = render(<WorkbenchPanel threadId="t1" />);
    await ready();
    expect(container.querySelector(".bu-shell--fullscreen")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "进入全屏" }));

    await waitFor(() =>
      expect(container.querySelector(".bu-shell--fullscreen")).not.toBeNull(),
    );
    expect(screen.getByRole("button", { name: "退出全屏（Esc）" })).toBeInTheDocument();
    // The graph is re-framed once the canvas has resized around the toggle.
    await waitFor(() => expect(spy.fits).toBeGreaterThan(0));

    // No step is selected, so Esc leaves fullscreen rather than the inspector.
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() =>
      expect(container.querySelector(".bu-shell--fullscreen")).toBeNull(),
    );
  });
});
