// Choosing a run's datasets on the step that reads them (the workbench
// redesign): no dataset bar above the canvas; the inspector's 输入 tab offers
// the slots that step consumes and writes the pick into the SAME tab-level
// fields the bar used to (raw_paths / fasta_path / annotation_path).
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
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

// The stub lists the steps and surfaces what the panel tells each card about
// its inputs.
vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  type NodeInputs = { missing: string[]; files: string[]; upstreamOnly: boolean };
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    {
      steps,
      onNodeClick,
      inputsByStep,
      flashSteps,
    }: {
      steps: { step_id: string; tool: string }[];
      onNodeClick: (id: string) => void;
      inputsByStep?: Map<string, NodeInputs>;
      flashSteps?: ReadonlySet<string>;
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
      steps.map((s) => {
        const info = inputsByStep?.get(s.step_id);
        return createElement(
          "div",
          {
            key: s.step_id,
            "data-testid": `wb-node-${s.step_id}`,
            "data-need": (info?.missing ?? []).join("、"),
            "data-files": (info?.files ?? []).map((p) => p.split("/").pop()).join(","),
            "data-upstream": String(info?.upstreamOnly ?? false),
            "data-flash": String(flashSteps?.has(s.step_id) ?? false),
            onClick: () => onNodeClick(s.step_id),
          },
          s.tool,
        );
      }),
    );
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

vi.mock("@/components/thread/file-tree-browser", async () => {
  const { createElement } = await import("react");
  const PICKABLE = ["/data/a.raw", "/data/b.raw", "/data/db.fasta", "/data/ann.tsv"];
  return {
    FileTreeBrowser: ({
      onSelect,
      onCancel,
      acceptExts,
    }: {
      onSelect: (p: string) => void;
      onCancel: () => void;
      acceptExts?: readonly string[];
    }) =>
      createElement(
        "div",
        { "data-testid": "ftb", "data-exts": (acceptExts ?? []).join(",") },
        ...PICKABLE.map((p) =>
          createElement(
            "button",
            { key: p, "data-testid": `ftb-${p}`, onClick: () => onSelect(p) },
            p,
          ),
        ),
        createElement("button", { key: "x", "data-testid": "ftb-cancel", onClick: onCancel }, "cancel"),
      ),
  };
});

function tool(name: string, exts: string[], extra: Partial<RegistryTool> = {}): RegistryTool {
  return {
    name, label: `L:${name}`, summary: "", family: ["bottom-up"], version: "1",
    origin: "builtin", available: true, unavailable_reason: null, multi_parent: "single",
    inputs: [{ role: "input", extensions: exts, required: true, multiple: true }],
    outputs: [], ...extra,
  };
}

const TOOLS = [
  tool("msconvert", [".raw", ".mzML"], {
    declared_inputs: [
      { role: "spectra", type: "raw", extensions: [".raw"], required: false, from: "nearest", as: null },
      { role: "spectra_mzml", type: "mzml", extensions: [".mzML"], required: false, from: "nearest", as: null },
    ],
  }),
  tool("msfragger-closed", [".mzML"], {
    declared_inputs: [
      { role: "spectra", type: "mzml", extensions: [".mzML"], required: false, from: "nearest", as: null },
      { role: "database", type: "fasta", extensions: [], required: true, from: "nearest", as: "param:database_path" },
    ],
  }),
  tool("percolator", [".pin"]),
  tool("tmtintegrator", [".tsv"], {
    declared_inputs: [{ role: "annotation", type: "annotation_tsv", required: true }],
  }),
];

/** A msconvert → F msfragger → P percolator → T tmtintegrator. */
function docWith(tab: Partial<GraphTab>): GraphDocV3 {
  const full: GraphTab = {
    tab_id: "t1", panel: "bottom-up", title: "Data", origin: "user",
    steps: [
      { step_id: "A", tool: "msconvert" },
      { step_id: "F", tool: "msfragger-closed" },
      { step_id: "P", tool: "percolator" },
      { step_id: "T", tool: "tmtintegrator" },
    ],
    edges: [{ from: "A", to: "F" }, { from: "F", to: "P" }, { from: "P", to: "T" }],
    positions: {}, runs: [], selection: [], raw_paths: [],
    ...tab,
  };
  return {
    schema_version: 3, active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [full], updated_at: "u0",
  };
}

function stubBackend(doc: GraphDocV3) {
  let stored = doc;
  let rev = 0;
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools\/([^?]+)/.test(url)) return { ok: false, status: 404, json: async () => ({}) } as Response;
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
    if (url.includes("/dag/preflight")) {
      return ok({
        valid: true, errors: [], warnings: [],
        execution_plan: { requires_confirmation: false, implicit_dependencies: [] },
      });
    }
    if (url.includes("/dag/submit")) {
      return ok({ ok: true, pre_ref: { job_group_id: "jg1", node_id: "n1", template_id: "t" } });
    }
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, saved: () => stored };
}

function submitBodies(fetchMock: ReturnType<typeof vi.fn>): Record<string, unknown>[] {
  return fetchMock.mock.calls
    .filter(([u]) => String(u).includes("/dag/submit"))
    .map(([, i]) => JSON.parse(String((i as RequestInit).body)));
}

const tab = (d: GraphDocV3) => d.tabs[0] as GraphTab;

/** Select a step and open its 概览 section, where its inputs are. */
async function openInputs(stepId: string) {
  fireEvent.click(await screen.findByTestId(`wb-node-${stepId}`));
  fireEvent.click(await screen.findByRole("tab", { name: "概览" }));
  return screen.findByTestId("inputs-section");
}

beforeEach(() => {
  vi.unstubAllGlobals();
});

afterEach(() => {
  cleanup();
  resetToolRegistry();
});

describe("WorkbenchPanel inputs chosen on the step", () => {
  it("has no dataset bar above the canvas", async () => {
    stubBackend(docWith({}));
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-A");
    expect(screen.queryByTestId("wb-datasets")).toBeNull();
  });

  it("offers spectra on the root step, the FASTA on the search step, the annotation on TMT-Integrator", async () => {
    stubBackend(docWith({}));
    render(<WorkbenchPanel threadId="t1" />);

    let section = await openInputs("A");
    await waitFor(() => expect(within(section).getByTestId("wb-input-slot-raw")).toBeInTheDocument());
    expect(within(section).queryByTestId("wb-input-slot-fasta")).toBeNull();
    expect(within(section).getByTestId("wb-input-slot-raw")).toHaveTextContent("全图共用");

    section = await openInputs("F");
    expect(within(section).getByTestId("wb-input-slot-fasta")).toBeInTheDocument();
    // Not a root: its spectra come from msconvert.
    expect(within(section).queryByTestId("wb-input-slot-raw")).toBeNull();

    section = await openInputs("T");
    await waitFor(() =>
      expect(within(section).getByTestId("wb-input-slot-annotation")).toBeInTheDocument(),
    );

    section = await openInputs("P");
    expect(within(section).queryByTestId(/wb-input-slot-/)).toBeNull();
  });

  it("writes picked spectra into raw_paths and registers nothing on the thread", async () => {
    const { fetchMock, saved } = stubBackend(docWith({}));
    render(<WorkbenchPanel threadId="t1" />);
    await openInputs("A");

    const pick = await screen.findByTestId("wb-input-pick-raw");
    expect(pick).toHaveTextContent("选择文件");
    fireEvent.click(pick);
    expect(screen.getByTestId("ftb").dataset.exts).toContain(".raw");
    fireEvent.click(screen.getByTestId("ftb-/data/a.raw"));
    await waitFor(() => expect(tab(saved()).raw_paths).toEqual(["/data/a.raw"]));

    // The pick only goes into the tab: reading outside the workspace needs no grant.
    const posts = fetchMock.mock.calls.filter(
      ([u, i]) => String(u).includes("/threads/") && (i as RequestInit | undefined)?.method === "POST",
    );
    expect(posts).toEqual([]);

    await waitFor(() => expect(screen.getByTestId("wb-input-pick-raw")).toHaveTextContent("添加文件"));
    fireEvent.click(screen.getByTestId("wb-input-pick-raw"));
    fireEvent.click(await screen.findByTestId("ftb-/data/b.raw"));
    await waitFor(() => expect(tab(saved()).raw_paths).toEqual(["/data/a.raw", "/data/b.raw"]));
    await waitFor(() =>
      expect(screen.getAllByTestId("wb-input-file-raw").map((el) => el.textContent)).toEqual([
        "a.raw", "b.raw",
      ]),
    );
  });

  it("keeps the FASTA and the annotation in their own fields", async () => {
    const { saved } = stubBackend(docWith({ raw_paths: ["/data/a.raw"] }));
    render(<WorkbenchPanel threadId="t1" />);

    await openInputs("F");
    fireEvent.click(await screen.findByTestId("wb-input-pick-fasta"));
    expect(screen.getByTestId("ftb").dataset.exts).toBe(".fasta,.fa,.fas");
    fireEvent.click(screen.getByTestId("ftb-/data/db.fasta"));
    await waitFor(() => expect(tab(saved()).fasta_path).toBe("/data/db.fasta"));
    await waitFor(() => expect(screen.getByTestId("wb-input-pick-fasta")).toHaveTextContent("更换文件"));

    await openInputs("T");
    fireEvent.click(await screen.findByTestId("wb-input-pick-annotation"));
    fireEvent.click(screen.getByTestId("ftb-/data/ann.tsv"));
    await waitFor(() => expect(tab(saved()).annotation_path).toBe("/data/ann.tsv"));

    expect(tab(saved()).raw_paths).toEqual(["/data/a.raw"]);
  });

  it("drops a file from the tab when it is removed", async () => {
    const { saved } = stubBackend(docWith({ raw_paths: ["/data/a.raw", "/data/b.raw"] }));
    render(<WorkbenchPanel threadId="t1" />);
    await openInputs("A");

    fireEvent.click(await screen.findByRole("button", { name: "移除 a.raw" }));

    await waitFor(() => expect(tab(saved()).raw_paths).toEqual(["/data/b.raw"]));
  });

  it("tells each card what it still needs, what it was given, or that it reads upstream", async () => {
    stubBackend(docWith({ raw_paths: ["/data/a.raw"] }));
    render(<WorkbenchPanel threadId="t1" />);

    await waitFor(() => expect(screen.getByTestId("wb-node-F")).toHaveAttribute("data-need", "序列库 FASTA"));
    expect(screen.getByTestId("wb-node-A")).toHaveAttribute("data-files", "a.raw");
    expect(screen.getByTestId("wb-node-A")).toHaveAttribute("data-need", "");
    expect(screen.getByTestId("wb-node-P")).toHaveAttribute("data-upstream", "true");
    expect(screen.getByTestId("wb-node-T")).toHaveAttribute("data-need", "通道注释");
  });

  it("says in the header how much data is still missing, then that it is complete", async () => {
    stubBackend(docWith({ raw_paths: ["/data/a.raw"] }));
    const first = render(<WorkbenchPanel threadId="t1" />);
    // FASTA for F, annotation for T.
    await waitFor(() => expect(screen.getByTestId("wb-readiness")).toHaveTextContent("缺少 2 项数据"));
    first.unmount();

    stubBackend(docWith({
      raw_paths: ["/data/a.raw"], fasta_path: "/data/db.fasta", annotation_path: "/data/ann.tsv",
    }));
    render(<WorkbenchPanel threadId="t1" />);
    await waitFor(() => expect(screen.getByTestId("wb-readiness")).toHaveTextContent("数据已齐备"));
  });

  it("refuses a run that would hit a step without its data, and 前往选择 opens that step's inputs", async () => {
    const { fetchMock } = stubBackend(docWith({
      raw_paths: ["/data/a.raw"], annotation_path: "/data/ann.tsv",
    }));
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    await waitFor(() => expect(screen.getByTestId("wb-node-F")).toHaveAttribute("data-need", "序列库 FASTA"));

    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));

    await waitFor(() => expect(vi.mocked(toast.warning)).toHaveBeenCalled());
    const [message, options] = vi.mocked(toast.warning).mock.calls.at(-1)!;
    expect(message).toBe("无法运行整图：L:msfragger-closed 缺少序列库 FASTA");
    await waitFor(() => expect(screen.getByTestId("wb-node-F")).toHaveAttribute("data-flash", "true"));
    expect(submitBodies(fetchMock)).toHaveLength(0);

    const action = (options as { action: { label: string; onClick: () => void } }).action;
    expect(action.label).toBe("前往选择");
    act(() => action.onClick());
    const section = await screen.findByTestId("inputs-section");
    expect(within(section).getByTestId("wb-input-slot-fasta")).toBeInTheDocument();
  });

  it("lets a scoped run through when the steps it covers have their data", async () => {
    const { fetchMock } = stubBackend(docWith({ raw_paths: ["/data/a.raw"] }));
    render(<WorkbenchPanel threadId="t1" />);

    fireEvent.click(await screen.findByTestId("wb-node-A"));
    fireEvent.click(screen.getByRole("button", { name: "选择运行范围" }));
    fireEvent.click(await screen.findByRole("menuitem", { name: "仅运行此步" }));

    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(1));
    expect(submitBodies(fetchMock)[0]).toMatchObject({ target_step_id: "A", scope: "single" });
  });

  it("still lists what the last run resolved, under the slots", async () => {
    stubBackend(docWith({}));
    render(<WorkbenchPanel threadId="t1" />);
    const section = await openInputs("F");
    expect(within(section).getByText("上游输入")).toBeInTheDocument();
    expect(within(section).getByText("L:msconvert")).toBeInTheDocument();
    expect(within(section).getByTestId("inputs-empty")).toBeInTheDocument();
  });
});
