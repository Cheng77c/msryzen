// 设置里停用的工具在工作台（设计稿 §2.5，验收第 12 条）：调色板不列出；
// 画布上已有的节点保留，节点卡与检查器写明「已在设置中停用」且参数只读——
// 与「环境不可用」分开说，两者可以同时成立。
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3 } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { WorkbenchPanel, workbenchPalette } from "./WorkbenchPanel";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

// The card itself is covered by node/NodeCard.test.tsx; the stub shows which
// steps the panel marks as disabled.
vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    {
      steps,
      disabledSteps,
      onNodeClick,
    }: {
      steps: { step_id: string; tool: string }[];
      disabledSteps?: ReadonlySet<string>;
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
            "data-disabled": String(disabledSteps?.has(s.step_id) ?? false),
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
    name, label: `L:${name}`, summary: "", family: ["bottom-up", "rescoring"],
    version: "1", origin: "builtin", enabled: true, available: true,
    unavailable_reason: null, multi_parent: "single", inputs: [], outputs: [],
    ...extra,
  };
}

const TOOLS = [
  tool("msconvert"),
  tool("msbooster", { enabled: false }),
  tool("promex", {
    enabled: false, available: false, unavailable_reason: "binary not found: /opt/promex",
  }),
  // An older backend sends no `enabled` at all.
  (({ enabled: _absent, ...rest }) => rest)(tool("legacy")) as RegistryTool,
];

const schema = (field: string) => ({
  params_schema: { title: field, properties: { [field]: { type: "integer", default: 1 } } },
  core_params: [field],
});
const DETAILS: Record<string, ReturnType<typeof schema>> = {
  msconvert: schema("threads"),
  msbooster: schema("fragment_tolerance"),
  promex: schema("max_charge"),
  legacy: schema("depth"),
};

function stubBackend() {
  const doc: GraphDocV3 = {
    schema_version: 3, active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [{
      tab_id: "t1", panel: "bottom-up", title: "Disabled", origin: "user",
      steps: [
        { step_id: "A", tool: "msconvert", params: { threads: 1 } },
        { step_id: "B", tool: "msbooster", params: { fragment_tolerance: 1 } },
        { step_id: "P", tool: "promex", params: { max_charge: 1 } },
      ],
      edges: [], positions: {}, runs: [], selection: [], raw_paths: [],
    }],
    updated_at: "u0",
  };
  const ok = (body: unknown) => ({ ok: true, status: 200, json: async () => body }) as Response;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const detail = /\/api\/tools\/([^?]+)/.exec(url);
    if (detail) {
      const name = decodeURIComponent(detail[1]);
      return ok({ ...TOOLS.find((t) => t.name === name), ...DETAILS[name] });
    }
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: TOOLS, invalid: [] });
    if (url.includes("/graph-docs")) {
      return init?.method === "PUT" ? ok({ ok: true, updated_at: "u1" }) : ok({ doc });
    }
    if (/\/threads\//.test(url)) return ok({ workspace: null, data_roots: [] });
    if (url.includes("/dag-tab-status")) return ok({ steps: {}, rev: "r1" });
    if (url.includes("/dag-tab-runs")) return ok({ runs: [] });
    if (url.includes("/api/nodes")) return ok({ nodes: [] });
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  }));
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

beforeEach(() => vi.unstubAllGlobals());
afterEach(() => {
  cleanup();
  resetToolRegistry();
});

describe("a tool disabled in settings, in the workbench", () => {
  it("is left out of the palette; a tool without the field stays", async () => {
    expect(workbenchPalette(TOOLS, "all").map((t) => t.id)).toEqual(["msconvert", "legacy"]);

    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    expect(await screen.findByText("L:msconvert")).toBeInTheDocument();
    expect(screen.getByText("L:legacy")).toBeInTheDocument();
    expect(screen.queryByText("L:msbooster")).toBeNull();
    expect(screen.queryByText("L:promex")).toBeNull();
  });

  it("keeps its existing nodes on the canvas, flagged as disabled", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:msconvert");

    expect(screen.getByTestId("wb-node-B")).toHaveAttribute("data-disabled", "true");
    expect(screen.getByTestId("wb-node-P")).toHaveAttribute("data-disabled", "true");
    expect(screen.getByTestId("wb-node-A")).toHaveAttribute("data-disabled", "false");
  });

  it("shows its parameters read-only, saying it was disabled in settings — not that the environment lacks it", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:msconvert");
    await openParams("B");

    expect(field("fragment_tolerance")).toBeDisabled();
    expect(screen.getByTestId("params-disabled")).toHaveTextContent("已在设置中停用");
    expect(screen.queryByTestId("params-unavailable")).toBeNull();
    // The head says so too, and offers no run of it.
    expect(screen.getByTestId("nd-verdict")).toHaveAttribute("data-kind", "disabled");
    expect(screen.getByTestId("nd-run-step")).toBeDisabled();
  });

  it("says both when a tool is disabled and also unavailable here", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:msconvert");
    await openParams("P");

    expect(field("max_charge")).toBeDisabled();
    expect(screen.getByTestId("params-disabled")).toHaveTextContent("已在设置中停用");
    expect(screen.getByTestId("params-unavailable")).toHaveTextContent(
      "binary not found: /opt/promex",
    );
  });

  it("leaves an enabled tool's parameters editable", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:msconvert");
    await openParams("A");

    expect(field("threads")).not.toBeDisabled();
    expect(screen.queryByTestId("params-disabled")).toBeNull();
    expect(screen.getByTestId("nd-run-step")).not.toBeDisabled();
  });
});
