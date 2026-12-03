// P5-W2: the workbench on the per-tab PATCH channel, end to end through the real panel and hook:
// a parameter edit is one set_fields op carrying its edited key; selecting a step or switching the
// tab writes nothing; a conflict is folded and said in a toast. (Setup shared with WorkbenchParams.)
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { WorkbenchPanel } from "./WorkbenchPanel";
import { fakeServer } from "@/hooks/p5w2/fake-server";
import { toast } from "sonner";


vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn(), warning: vi.fn(), dismiss: vi.fn() }) }));

vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    {
      steps,
      onNodeClick,
    }: {
      steps: { step_id: string; tool: string }[];
      onNodeClick: (id: string) => void;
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
      null,
      steps.map((s) =>
        createElement(
          "div",
          {
            key: s.step_id,
            "data-testid": `wb-node-${s.step_id}`,
            onClick: () => onNodeClick(s.step_id),
          },
          s.tool,
        ),
      ),
    );
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

function tool(name: string, extra: Partial<RegistryTool> = {}): RegistryTool {
  return {
    name, label: `L:${name}`, summary: `about ${name}`, family: ["bottom-up"],
    version: "1", origin: "builtin", available: true, unavailable_reason: null,
    multi_parent: "single", inputs: [], outputs: [], ...extra,
  };
}

const TOOLS = [
  tool("msconvert"),
  tool("ws-demo", { origin: "workspace", label: "WS Demo" }),
  tool("promex", {
    available: false, unavailable_reason: "binary not found: /opt/promex",
  }),
  tool("fat"),
];

/** A tool with more fields than fit at a glance: two core, six advanced. */
const FAT_PROPS: Record<string, unknown> = {
  tolerance: { type: "number", default: 20, description: "precursor window" },
  enzyme: { type: "string", enum: ["trypsin", "lys_c"], default: "trypsin", description: "digestion enzyme" },
  ...Object.fromEntries(
    ["alpha", "beta", "gamma", "delta", "epsilon"].map((n) => [
      n, { type: "integer", default: 1, description: `knob ${n}` },
    ]),
  ),
  decoys: { type: "boolean", default: true, description: "search decoys" },
};

/** `GET /api/tools/{name}` — the schema the form is built from. `core_params`
 *  are the fields shown outside the Advanced fold. */
const DETAILS: Record<string, { params_schema: unknown; core_params: string[] }> = {
  msconvert: {
    params_schema: {
      title: "msconvert",
      properties: { threads: { type: "integer", default: 4, description: "worker threads" } },
    },
    core_params: ["threads"],
  },
  // Nothing in src/generated/ describes this one: only the registry can.
  "ws-demo": {
    params_schema: {
      title: "ws-demo",
      properties: { chunk_size: { type: "integer", default: 64, description: "rows per chunk" } },
    },
    core_params: ["chunk_size"],
  },
  fat: {
    params_schema: { title: "fat", properties: FAT_PROPS },
    core_params: ["tolerance", "enzyme"],
  },
  promex: {
    params_schema: {
      title: "promex",
      properties: { max_charge: { type: "integer", default: 30, description: "max charge" } },
    },
    core_params: ["max_charge"],
  },
};

function doc(): GraphDocV3 {
  const tab: GraphTab = {
    tab_id: "t1", panel: "bottom-up", title: "Params", origin: "user",
    steps: [
      { step_id: "A", tool: "msconvert", params: { threads: 4 } },
      { step_id: "W", tool: "ws-demo", params: {} },
      { step_id: "P", tool: "promex", params: { max_charge: 30 } },
      // gamma differs from its default, tolerance equals it.
      { step_id: "F", tool: "fat", params: { tolerance: 20, gamma: 7 } },
    ],
    edges: [], runs: [], selection: [],
    positions: { A: { x: 0, y: 0 }, W: { x: 300, y: 0 }, P: { x: 600, y: 0 }, F: { x: 900, y: 0 } },
    raw_paths: ["/data/x.raw"],
  };
  return {
    schema_version: 3, active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [tab], updated_at: "u0",
  };
}

function stubBackend() {
  const server = fakeServer(doc());
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const detail = /\/api\/tools\/([^?]+)/.exec(url);
    if (detail) {
      const name = decodeURIComponent(detail[1]);
      const t = TOOLS.find((x) => x.name === name);
      if (!t || !DETAILS[name]) return { ok: false, status: 404, json: async () => ({}) } as Response;
      return ok({ ...t, ...DETAILS[name] });
    }
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: TOOLS, invalid: [] });
    if (url.includes("/graph-docs")) return server.handler(input, init);
    if (/\/threads\//.test(url)) return ok({ workspace: null, data_roots: [] });
    if (url.includes("/dag-tab-status")) return ok({ steps: {}, rev: "r1" });
    if (url.includes("/dag-tab-runs")) return ok({ runs: [] });
    if (url.includes("/api/nodes")) return ok({ nodes: [] });
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return server;
}

function field(name: string): HTMLInputElement {
  const el = screen.getByTestId("params-section").querySelector(`[data-field="${name}"] input`);
  if (!el) throw new Error(`no field ${name}`);
  return el as HTMLInputElement;
}

async function openParams(stepId: string) {
  fireEvent.click(await screen.findByTestId(`wb-node-${stepId}`));
  fireEvent.click(await screen.findByRole("tab", { name: "参数" }));
  await screen.findByTestId("params-section");
}

const paramsOf = (t: { steps?: unknown[] } | undefined, stepId: string) =>
  ((t?.steps ?? []) as Array<{ step_id: string; params?: Record<string, unknown> }>).find((s) => s.step_id === stepId)?.params ?? {};

beforeEach(() => {
  vi.unstubAllGlobals();
  vi.mocked(toast.warning).mockClear();
});
afterEach(() => {
  cleanup();
  resetToolRegistry();
});

describe("WorkbenchPanel on PATCH /graph-docs", () => {
  it("selecting a step writes nothing", async () => {
    const s = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("A");
    await new Promise((r) => setTimeout(r, 400));
    expect(s.state.requests).toHaveLength(0);
  });

  it("a parameter edit is one set_fields op with its edited key", async () => {
    const s = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("A");
    fireEvent.change(field("threads"), { target: { value: "8" } });
    await waitFor(() => expect(paramsOf(s.tab("t1"), "A")).toEqual({ threads: 8 }));
    expect(s.puts()).toHaveLength(0);
    const ops = s.patches().flatMap((p) => p.body.ops);
    expect(ops).toHaveLength(1);
    expect(ops[0]).toMatchObject({ op: "set_fields", tab_id: "t1", base_rev: 1, edited_keys: { t1: { A: ["threads"] } } });
    expect(Object.keys(ops[0].fields)).toEqual(["steps"]);
  });

  it("a conflict on the graph is folded and said", async () => {
    const s = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("A");
    s.write((d) => { d.tabs[0].steps[0].params = { threads: 2 }; }); // another window, unseen here
    fireEvent.change(field("threads"), { target: { value: "8" } });
    await waitFor(() => expect(vi.mocked(toast.warning)).toHaveBeenCalled());
    expect(String(vi.mocked(toast.warning).mock.calls[0][0])).toContain("已在别处修改");
    expect(paramsOf(s.tab("t1"), "A")).toEqual({ threads: 2 });
    expect(s.patches()).toHaveLength(1); // folded, not retried
  });
});
