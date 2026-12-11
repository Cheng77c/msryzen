// The workbench's parameter editing (C2c Task 2): the inspector's 参数 tab
// renders the selected step's tool schema — the registry's copy first, so a
// workspace pack the bundle knows nothing about still gets a form — and an
// edit lands in the graph document.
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
    edges: [], positions: {}, runs: [], selection: [],
    raw_paths: ["/data/x.raw"],
  };
  return {
    schema_version: 3, active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [tab], updated_at: "u0",
  };
}

function stubBackend() {
  let stored = doc();
  let rev = 0;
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
    if (/\/threads\//.test(url)) return ok({ workspace: null, data_roots: [] });
    if (url.includes("/dag-tab-status")) return ok({ steps: {}, rev: "r1" });
    if (url.includes("/dag-tab-runs")) return ok({ runs: [] });
    if (url.includes("/api/nodes")) return ok({ nodes: [] });
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, saved: () => stored };
}

function paramsOf(d: GraphDocV3, stepId: string): Record<string, unknown> {
  const step = d.tabs[0].steps.find((s) => s.step_id === stepId) as
    | { params?: Record<string, unknown> }
    | undefined;
  return step?.params ?? {};
}

function putBodies(fetchMock: ReturnType<typeof vi.fn>): Array<Record<string, unknown>> {
  return fetchMock.mock.calls
    .filter(([u, i]) => String(u).includes("/graph-docs") && (i as RequestInit | undefined)?.method === "PUT")
    .map(([, i]) => JSON.parse(String((i as RequestInit).body)));
}

/** The input rendered for one schema field. */
function field(name: string): HTMLInputElement {
  const el = screen
    .getByTestId("params-section")
    .querySelector(`[data-field="${name}"] input`);
  if (!el) throw new Error(`no field ${name}`);
  return el as HTMLInputElement;
}

/** Select a step and open the 参数 tab. */
async function openParams(stepId: string) {
  fireEvent.click(await screen.findByTestId(`wb-node-${stepId}`));
  fireEvent.click(await screen.findByRole("tab", { name: "参数" }));
  await screen.findByTestId("params-section");
}

beforeEach(() => {
  vi.unstubAllGlobals();
});

afterEach(() => {
  cleanup();
  resetToolRegistry();
});


/** P5-W2: the steps this window has selected in a tab (window-local, sessionStorage per thread; never written). */
const windowSelection = (thread: string, tab: string): string[] =>
  (JSON.parse(window.sessionStorage.getItem(`wb.view.${thread}`) ?? "{}").sel ?? {})[tab] ?? [];

describe("WorkbenchPanel parameter editing", () => {
  it("writes an edited parameter back to the step in the graph document", async () => {
    const { saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("A");

    fireEvent.change(field("threads"), { target: { value: "8" } });

    await waitFor(() => expect(paramsOf(saved(), "A")).toEqual({ threads: 8 }));
  });

  it("sends the key the user edited with the write, for its tab and step only", async () => {
    const { fetchMock } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("A");

    fireEvent.change(field("threads"), { target: { value: "8" } });

    await waitFor(() =>
      expect(putBodies(fetchMock).some((b) => b.edited_keys !== undefined)).toBe(true),
    );
    const withKeys = putBodies(fetchMock).filter((b) => b.edited_keys !== undefined);
    expect(withKeys).toHaveLength(1);
    expect(withKeys[0].edited_keys).toEqual({ t1: { A: ["threads"] } });
  });

  it("builds the form from the registry for a workspace tool the bundle has no schema for", async () => {
    const { saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("W");

    expect(field("chunk_size")).toBeInTheDocument();
    fireEvent.change(field("chunk_size"), { target: { value: "128" } });

    await waitFor(() => expect(paramsOf(saved(), "W")).toEqual({ chunk_size: 128 }));
  });

  it("shows an unavailable tool read-only, and says why it cannot run", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("P");

    expect(field("max_charge")).toBeDisabled();
    expect(screen.getByTestId("params-unavailable")).toHaveTextContent(
      "binary not found: /opt/promex",
    );
  });

  it("selecting a step does not itself rewrite that step's params", async () => {
    const { saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("A");

    // The form reports its values on mount; that must not count as an edit.
    await waitFor(() => expect(windowSelection("t1", saved().tabs[0].tab_id)).toEqual(["A"]));
    expect(paramsOf(saved(), "A")).toEqual({ threads: 4 });
  });

  it("shows each newly selected step its own values, not the last one's", async () => {
    const { saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("A");
    fireEvent.change(field("threads"), { target: { value: "8" } });
    await waitFor(() => expect(paramsOf(saved(), "A")).toEqual({ threads: 8 }));

    // A second msconvert step, still on its own default.
    fireEvent.click(screen.getByTestId("wb-node-P"));
    await screen.findByTestId("params-section");
    fireEvent.click(screen.getByTestId("wb-node-A"));

    await waitFor(() => expect(field("threads").value).toBe("8"));
    expect(paramsOf(saved(), "P")).toEqual({ max_charge: 30 });
  });

  it("leads with the fields changed from their defaults, marked, the rest in place", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("F");

    const section = screen.getByTestId("params-section");
    const modified = section.querySelector('[data-section="modified"]')!;
    expect(modified).toHaveTextContent("已修改（1）");
    expect(modified.querySelector('[data-field="gamma"]')).toHaveAttribute("data-modified", "true");
    // A value equal to its default is not a change.
    expect(section.querySelector('[data-section="primary"] [data-field="tolerance"]')).not.toHaveAttribute("data-modified");
    // The other advanced fields (gamma has moved up) stay folded.
    expect(section.querySelector('[data-field="alpha"]')).toBeNull();
    expect(screen.getByRole("button", { name: "显示全部参数" })).toHaveAttribute("aria-expanded", "false");
  });

  it("marks a field the moment it is changed, without moving it", async () => {
    const { saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("F");

    fireEvent.change(field("tolerance"), { target: { value: "10" } });
    const row = screen.getByTestId("params-section").querySelector('[data-field="tolerance"]')!;
    expect(row).toHaveAttribute("data-modified", "true");
    expect(row.closest("[data-section]")).toHaveAttribute("data-section", "primary");
    await waitFor(() => expect(paramsOf(saved(), "F")).toMatchObject({ tolerance: 10 }));
  });

  it("searches names and descriptions, folded fields included", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("F");

    fireEvent.change(screen.getByTestId("params-search"), { target: { value: "knob DEL" } });
    const section = screen.getByTestId("params-section");
    expect([...section.querySelectorAll("[data-field]")].map((e) => e.getAttribute("data-field"))).toEqual(["delta"]);

    fireEvent.change(screen.getByTestId("params-search"), { target: { value: "nothing like it" } });
    expect(screen.getByTestId("params-no-match")).toHaveTextContent("没有匹配的参数");
  });

  it("names an unset choice by its default, and switches in words", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("F");

    const section = screen.getByTestId("params-section");
    expect(section.querySelector('[data-field="enzyme"] option[value=""]')).toHaveTextContent("默认（trypsin）");
    fireEvent.click(screen.getByRole("button", { name: "显示全部参数" }));
    expect(section.querySelector('[data-field="decoys"]')).toHaveTextContent("关闭");
  });

  it("offers no search for a tool with only a few fields", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await openParams("A");
    expect(screen.queryByTestId("params-search")).toBeNull();
  });

  it("shows an error state when the registry schema fetch fails instead of falling back", async () => {
    const { fetchMock } = stubBackend();
    const baseImpl = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/tools/msconvert")) {
        return { ok: false, status: 503, json: async () => ({}) } as Response;
      }
      return baseImpl(input, init);
    });

    render(<WorkbenchPanel threadId="t1" />);
    await openParams("A");

    expect(await screen.findByTestId("params-schema-error")).toHaveTextContent("503");
    expect(screen.queryByTestId("params-empty")).toBeNull();
  });

  it("displays the backend rejection reason when passthrough hits a protected option", async () => {
    const { fetchMock, saved } = stubBackend();
    const baseImpl = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/tools/ws-demo/check-passthrough")) {
        return {
          ok: true,
          json: async () => ({
            valid: false,
            errors: [{ field: "extra_cmdline", message: "protected option --decoy rejected", code: "PARAM_EXTRA_CONFLICT" }],
            warnings: [],
          }),
        } as Response;
      }
      if (url.includes("/api/tools/ws-demo")) {
        return {
          ok: true,
          json: async () => ({
            ...TOOLS[1],
            params_schema: {
              title: "ws-demo",
              properties: {
                chunk_size: { type: "integer", default: 64, description: "rows per chunk" },
                extra_cmdline: { type: "string", default: "", description: "extra flags" },
              },
            },
            core_params: ["chunk_size"],
            escape_hatches: [{ param: "extra_cmdline", style: "argv" }],
          }),
        } as Response;
      }
      return baseImpl(input, init);
    });

    render(<WorkbenchPanel threadId="t1" />);
    await openParams("W");

    const passthrough = await screen.findByLabelText(/原生参数透传/);
    fireEvent.change(passthrough, { target: { value: "--decoy" } });

    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent("protected option --decoy rejected"),
    );
    await waitFor(() =>
      expect(paramsOf(saved(), "W")).toEqual({ extra_cmdline: "--decoy" }),
    );
  });

  it("keeps per-param passthrough results on rapid multi-hatch edits and drops stale results on step switch", async () => {
    const { fetchMock } = stubBackend();
    const baseImpl = fetchMock.getMockImplementation()!;
    const convertResolvers: Array<(r: Response) => void> = [];
    let resolveLibrary!: (r: Response) => void;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/tools/ws-demo/check-passthrough")) {
        if (url.includes("param=extra_convert_cmdline")) {
          return new Promise<Response>((r) => {
            convertResolvers.push(r);
          });
        }
        if (url.includes("param=extra_library_cmdline")) {
          return new Promise<Response>((r) => {
            resolveLibrary = r;
          });
        }
      }
      if (url.includes("/api/tools/ws-demo")) {
        return {
          ok: true,
          json: async () => ({
            ...TOOLS[1],
            params_schema: {
              title: "ws-demo",
              properties: {
                chunk_size: { type: "integer", default: 64, description: "rows per chunk" },
                extra_convert_cmdline: { type: "string", default: "", description: "convert flags" },
                extra_library_cmdline: { type: "string", default: "", description: "library flags" },
              },
            },
            core_params: ["chunk_size"],
            escape_hatches: [
              { param: "extra_convert_cmdline", style: "argv", program: "convert" },
              { param: "extra_library_cmdline", style: "argv", program: "library" },
            ],
          }),
        } as Response;
      }
      return baseImpl(input, init);
    });

    render(<WorkbenchPanel threadId="t1" />);
    await openParams("W");

    const convertInput = await screen.findByLabelText(/原生参数透传 \(convert\)/);
    const libraryInput = await screen.findByLabelText(/原生参数透传 \(library\)/);
    fireEvent.change(convertInput, { target: { value: "--bad-conv" } });
    fireEvent.change(libraryInput, { target: { value: "--bad-lib" } });

    await waitFor(() => expect(convertResolvers).toHaveLength(1));
    await waitFor(() => expect(resolveLibrary).toBeDefined());

    resolveLibrary({
      ok: true,
      json: async () => ({
        valid: false,
        errors: [{ field: "extra_library_cmdline", message: "library error", code: "PARAM_EXTRA_CONFLICT" }],
        warnings: [],
      }),
    } as Response);
    convertResolvers[0]({
      ok: true,
      json: async () => ({
        valid: false,
        errors: [{ field: "extra_convert_cmdline", message: "convert error", code: "PARAM_EXTRA_CONFLICT" }],
        warnings: [],
      }),
    } as Response);

    await waitFor(() => {
      const alerts = screen.getAllByRole("alert").map((el) => el.textContent ?? "");
      expect(alerts).toContain("convert error");
      expect(alerts).toContain("library error");
    });

    // Switch step while a new passthrough check on step W is in flight; its late response must be ignored.
    fireEvent.change(convertInput, { target: { value: "--stale-from-w" } });
    await waitFor(() => expect(convertResolvers).toHaveLength(2));
    fireEvent.click(screen.getByTestId("wb-node-A"));
    await screen.findByTestId("params-section");
    convertResolvers[1]({
      ok: true,
      json: async () => ({
        valid: false,
        errors: [{ field: "extra_convert_cmdline", message: "stale step W error", code: "PARAM_EXTRA_CONFLICT" }],
        warnings: [],
      }),
    } as Response);
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.queryByText("stale step W error")).toBeNull();
  });
});
