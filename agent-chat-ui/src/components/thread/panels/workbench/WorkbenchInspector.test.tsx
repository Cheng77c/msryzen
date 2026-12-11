// The inspector's four sections (docs/design/workbench-node-detail.md §3.1):
// 概览 (inputs + provenance) / 参数 / 运行 (log + history) / 结果 (facts +
// products). Each answers a different question about the selected step, and
// each part has to say "nothing yet" rather than break on a step that has
// never run.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { resetArtifactTypes } from "@/lib/tool-registry/artifact-types";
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
  tool("msconvert", {
    declared_inputs: [
      { role: "spectra", type: "raw", extensions: [".raw"], required: false, from: "nearest", as: null },
      { role: "spectra_mzml", type: "mzml", extensions: [".mzML"], required: false, from: "nearest", as: null },
    ],
  }),
  tool("philosopher-database", {
    declared_inputs: [
      { role: "database", type: "fasta", extensions: [".fasta", ".fa"], required: true, from: "nearest", as: null },
    ],
    declared_outputs: [{ pattern: "*-decoys-*.fas", type: "fasta.target_decoy", required: true }],
  }),
  // Its .tsv is a psm_tsv, which the viewer registry shows with its facts;
  // it also declares prsm_tsv as a viewer-td-capable output type.
  tool("toppic", {
    declared_outputs: [
      { pattern: "*_prsm*.tsv", type: "prsm_tsv" },
      { pattern: "*.tsv", type: "psm_tsv" },
    ],
  }),
  tool("percolator"),
];

/** D → (param injection) → B, A → B; E has never run. */
function doc(): GraphDocV3 {
  const tab: GraphTab = {
    tab_id: "t1", panel: "bottom-up", title: "Inspect", origin: "user",
    steps: [
      { step_id: "D", tool: "philosopher-database" },
      { step_id: "A", tool: "msconvert" },
      { step_id: "B", tool: "toppic" },
      { step_id: "E", tool: "percolator" },
    ],
    edges: [{ from: "A", to: "B" }],
    positions: {}, runs: [], selection: [],
    raw_paths: ["/data/x.raw"],
  };
  return {
    schema_version: 3, active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [tab], updated_at: "u0",
  };
}

/** What /dag-tab-status reports: the latest run per step, with the inputs it
 *  actually resolved. E is absent — it has never run.
 *
 *  Loosely typed on purpose: individual tests swap a step's `resolved_inputs`
 *  for a shape the backend also produces (a role-less group, a legacy Chinese
 *  role), and the literal's inferred type would refuse those. */
const STATUS: Record<string, Record<string, unknown>> = {
  D: {
    node_id: "node-D", status: "COMPLETED", output_files: ["/db/td.fasta"],
    resolved_inputs: [{
      files: ["/db/target.fasta"], source_step_id: null, source_tool: null,
      wiring: "exposure", role: "fasta",
    }],
  },
  A: {
    node_id: "node-A", status: "COMPLETED", output_files: ["/out/A.mzML"],
    resolved_inputs: [{
      files: ["/data/x.raw"], source_step_id: null, source_tool: null,
      wiring: "exposure", role: "spectra",
    }],
  },
  B: {
    node_id: "node-B", status: "COMPLETED",
    output_files: ["/out/psm.tsv", "/out/workdir"],
    resolved_inputs: [
      {
        files: ["/out/A.mzML"], source_step_id: "A", source_tool: "msconvert",
        wiring: "edge", role: "spectra",
      },
      {
        files: ["/db/td.fasta"], source_step_id: "D",
        source_tool: "philosopher-database",
        wiring: "param_injection", role: "database",
      },
    ],
  },
};

const FACTS = { psm: { file: "/out/psm.tsv", rows: 1200, target: 1100, decoy: 100 } };

const B_RUNS = [{
  node_id: "node-B", status: "COMPLETED",
  submitted_at: "2026-09-12T08:30:00Z", finished_at: "2026-09-12T08:41:00Z",
  duration_seconds: 660, output_files: ["/out/psm.tsv"], params: {},
}];

/** /node-artifacts as the backend declares it: one entry per run node. */
const declared = (path: string, viewers: { id: string; available: boolean }[]) => ({
  node_id: "x", origin_node_id: "x", via: "own",
  artifacts: [{ path, type: "psm_tsv", size: 42, kind: "file", viewers }],
});

const requestedUrl = (fragment: string) =>
  (globalThis.fetch as unknown as { mock: { calls: unknown[][] } }).mock.calls.some((c) =>
    String(c[0]).includes(fragment));
/** Let an answer that already arrived be applied to the screen. */
const settle = () => act(async () => { await new Promise((r) => setTimeout(r, 30)); });

function stubBackend(
  status: Record<string, unknown> = STATUS,
  artifacts: Record<string, unknown> = {},
  options: {
    document?: GraphDocV3;
    statusByTab?: Record<string, Record<string, unknown>>;
    nodes?: Record<string, Record<string, unknown> | null>;
    runs?: Record<string, unknown[]>;
  } = {},
) {
  let stored = options.document ?? doc();
  let rev = 0;
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  const bad = (status: number) =>
    ({ ok: false, status, json: async () => ({}) }) as Response;

  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools\/([^?]+)/.test(url)) return bad(404); // bundled schema applies
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: TOOLS, invalid: [] });
    if (url.includes("/artifact-types")) {
      return ok({ types: [{ id: "psm_tsv", parent: null, extensions: [".tsv"], description: "PSM 表" }] });
    }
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
    if (url.includes("/dag-tab-status")) {
      const tabId = new URL(url, "http://x").searchParams.get("tab_id") ?? "";
      return ok({ steps: options.statusByTab?.[tabId] ?? status, rev: "r1" });
    }
    if (url.includes("/dag-tab-runs/steps/") && options.runs) {
      const stepId = new URL(url, "http://x").pathname.split("/").pop() ?? "";
      return ok({ runs: options.runs[stepId] ?? [] });
    }
    if (url.includes("/dag-tab-runs/steps/B")) return ok({ runs: B_RUNS });
    if (url.includes("/dag-tab-runs")) return ok({ runs: [] });
    if (url.includes("/api/nodes")) {
      const ids = new URL(url, "http://x").searchParams.get("node_ids") ?? "";
      return ok({
        nodes: ids.split(",").filter((id) => id && options.nodes?.[id] !== null).map((id) => ({
          node_id: id,
          params: {},
          status: "COMPLETED",
          output_dir: `/out/${id}`,
          started_at: "2026-09-12T08:30:00Z",
          finished_at: "2026-09-12T08:41:34Z",
          metadata: id === "node-B" ? { execution: { facts: FACTS } } : {},
          ...options.nodes?.[id],
        })),
      });
    }
    if (url.includes("/api/logs")) {
      return ok({ lines: ["toppic starting", "toppic done"], offset: 27, done: true, status: "COMPLETED" });
    }
    if (url.includes("/api/node-artifacts")) {
      const id = new URL(url, "http://x").searchParams.get("node_id") ?? "";
      return id in artifacts ? ok(artifacts[id]) : bad(404);
    }
    if (url.includes("/api/node-output")) {
      return ok({
        ok: true, path: "/out/psm.tsv", size_bytes: 42,
        preview: "Prsm ID\tScan", truncated_bytes: false, lines_returned: 1,
      });
    }
    if (url.includes("/api/visualize")) {
      const nodeId = JSON.parse(String(init?.body ?? "{}")).node_id as string;
      return ok({ viewable: true, slug: `node-${nodeId}`,
                  url: `https://viewer.example.org/datasets/node-${nodeId}` });
    }
    if (url.includes("/api/list-dir")) {
      const path = JSON.parse(String(init?.body ?? "{}")).path as string;
      // Only the directory product lists; a regular file is refused, which is
      // how a product is known to be a directory at all.
      if (path === "/out/workdir") {
        return ok({
          path,
          entries: [
            { name: "interact.pep.xml", is_dir: false, size: 120 },
            { name: "sub", is_dir: true },
          ],
        });
      }
      return bad(400);
    }
    return bad(404);
  });
  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, saved: () => stored };
}

const FIXED_PATH = "/out/fixed.mzML";
const CLONE_PATH = "/out/clone.tsv";
const FIXED_RUN = {
  node_id: "fixed-origin", status: "COMPLETED", output_files: [FIXED_PATH],
  submitted_at: "2026-09-12T08:30:00Z", finished_at: "2026-09-12T08:41:00Z",
  duration_seconds: 660, error_message: null, resolved_inputs: [],
};

/** The real F2 shape: only the clone's executed successor has a node there;
 *  the upstream is a reference to a completed node from the source tab. */
function pinnedBackend(options: {
  ownUpstream?: boolean;
  nodes?: Record<string, Record<string, unknown> | null>;
} = {}) {
  const source = { ...doc().tabs[0], tab_id: "source", title: "Source", steps: [{ step_id: "A", tool: "msconvert" }], edges: [] };
  const clone = {
    ...doc().tabs[0], tab_id: "clone", title: "Clone",
    steps: [
      { step_id: "A", tool: "msconvert", pinned_run: { node_id: "fixed-origin", output_files: [FIXED_PATH, "/unclaimed.txt"] } },
      { step_id: "B", tool: "toppic" },
    ],
  };
  const cloneStatus = {
    B: { ...STATUS.B, node_id: "clone-successor", output_files: [CLONE_PATH] },
    ...(options.ownUpstream ? { A: { ...STATUS.A, node_id: "clone-upstream", output_files: ["/out/own.mzML"] } } : {}),
  };
  return stubBackend({}, {
    "fixed-origin": declared(FIXED_PATH, [{ id: "table", available: true }, { id: "viewer-td", available: true }]),
    "clone-successor": declared(CLONE_PATH, [{ id: "table", available: true }, { id: "viewer-td", available: true }]),
  }, {
    document: { ...doc(), active_tab_id: "clone", panel_active: { "top-down": null, "bottom-up": "clone" }, tabs: [source, clone] },
    statusByTab: { source: { A: { ...STATUS.A, node_id: "source-latest", output_files: ["/out/new.mzML"] } }, clone: cloneStatus },
    nodes: { "fixed-origin": FIXED_RUN, ...options.nodes },
    runs: { A: [FIXED_RUN] },
  });
}

function requestedNodeIds(fetchMock: ReturnType<typeof vi.fn>, route: string) {
  return fetchMock.mock.calls
    .filter(([url]) => new URL(String(url), "http://x").pathname === `/api/${route}`)
    .map(([url]) => new URL(String(url), "http://x").searchParams.get("node_id"));
}

/** Select a step, then open one inspector section by its label. */
async function open(stepId: string, tabLabel: string) {
  fireEvent.click(await screen.findByTestId(`wb-node-${stepId}`));
  fireEvent.click(await screen.findByRole("tab", { name: tabLabel }));
}

beforeEach(() => {
  vi.unstubAllGlobals();
});

afterEach(() => {
  cleanup();
  resetToolRegistry();
  resetArtifactTypes();
});

describe("WorkbenchPanel fixed-source inspector (FIX-WIN-F2)", () => {
  it("previews the fixed origin and opens its viewer while the clone's successor keeps its own node", async () => {
    const { fetchMock } = pinnedBackend();
    const opened = vi.fn();
    vi.stubGlobal("open", opened);
    render(<WorkbenchPanel threadId="t1" />);
    await open("A", "结果");

    fireEvent.click(await screen.findByTestId(`output-item-${FIXED_PATH}`));
    expect(screen.queryByTestId("output-item-/unclaimed.txt")).toBeNull();
    await screen.findByTestId("bu-output-pre");
    expect(requestedNodeIds(fetchMock, "node-artifacts")).toContain("fixed-origin");
    expect(requestedNodeIds(fetchMock, "node-output")).toEqual(["fixed-origin"]);
    fireEvent.click(await screen.findByTestId("open-in-viewer"));
    await waitFor(() => expect(opened).toHaveBeenCalledWith(
      "https://viewer.example.org/datasets/node-fixed-origin", "_blank", "noopener",
    ));

    await open("B", "结果");
    expect(screen.queryByTestId(`output-item-${FIXED_PATH}`)).toBeNull();
    fireEvent.click(await screen.findByTestId(`output-item-${CLONE_PATH}`));
    await screen.findByTestId("bu-output-pre");
    expect(requestedNodeIds(fetchMock, "node-output")).toEqual(["fixed-origin", "clone-successor"]);
    expect(requestedNodeIds(fetchMock, "node-artifacts")).toContain("clone-successor");
    fireEvent.click(await screen.findByTestId("open-in-viewer"));
    await waitFor(() => expect(opened).toHaveBeenCalledWith(
      "https://viewer.example.org/datasets/node-clone-successor", "_blank", "noopener",
    ));
    expect(fetchMock.mock.calls.filter(([url]) => String(url).includes("/dag/submit"))).toHaveLength(0);
  });

  it("keeps the pinned version after the source tab or clone upstream has a newer run", async () => {
    const { fetchMock } = pinnedBackend({ ownUpstream: true });
    render(<WorkbenchPanel threadId="t1" />);
    await open("A", "结果");
    await screen.findByTestId(`output-item-${FIXED_PATH}`);
    expect(screen.queryByTestId("output-item-/out/own.mzML")).toBeNull();

    fireEvent.click(screen.getByRole("tab", { name: /Source/ }));
    await open("A", "结果");
    await screen.findByTestId("output-item-/out/new.mzML");
    expect(screen.queryByTestId(`output-item-${FIXED_PATH}`)).toBeNull();
    fireEvent.click(screen.getByRole("tab", { name: /Clone/ }));
    await open("A", "结果");
    fireEvent.click(await screen.findByTestId(`output-item-${FIXED_PATH}`));
    await screen.findByTestId("bu-output-pre");
    expect(requestedNodeIds(fetchMock, "node-output")).toEqual(["fixed-origin"]);
  });

  it("returns to the clone's own run after unpinning an already displayed origin", async () => {
    const { saved } = pinnedBackend({ ownUpstream: true });
    render(<WorkbenchPanel threadId="t1" />);
    await open("A", "结果");
    await screen.findByTestId(`output-item-${FIXED_PATH}`);
    fireEvent.click(screen.getByRole("tab", { name: "运行" }));
    fireEvent.click(await screen.findByTestId("run-pin-fixed-origin"));
    await waitFor(() => expect(saved().tabs[1].steps[0]).not.toHaveProperty("pinned_run"));
    fireEvent.click(screen.getByRole("tab", { name: "结果" }));
    await screen.findByTestId("output-item-/out/own.mzML");
    expect(screen.queryByTestId(`output-item-${FIXED_PATH}`)).toBeNull();
  });

  it.each(["step", "tab", "unpin"] as const)("drops a late origin body after changing %s", async (change) => {
    const { fetchMock } = pinnedBackend({ ownUpstream: true });
    let release!: (body: unknown) => void;
    const delayed = new Promise((resolve) => { release = resolve; });
    let deferFirst = true;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input) === "/api/nodes?node_ids=fixed-origin" && deferFirst) {
        deferFirst = false;
        return { ok: true, json: () => delayed } as Response;
      }
      return fetchMock(input, init);
    }));
    render(<WorkbenchPanel threadId="t1" />);
    await open("A", "结果");
    await waitFor(() => expect(deferFirst).toBe(false));
    expect(screen.queryByTestId("output-item-/out/own.mzML")).toBeNull();

    let currentFile: string;
    if (change === "step") {
      await open("B", "结果");
      currentFile = CLONE_PATH;
    } else if (change === "tab") {
      fireEvent.click(screen.getByRole("tab", { name: /Source/ }));
      await open("A", "结果");
      currentFile = "/out/new.mzML";
    } else {
      fireEvent.click(screen.getByRole("tab", { name: "运行" }));
      fireEvent.click(await screen.findByTestId("run-pin-fixed-origin"));
      fireEvent.click(screen.getByRole("tab", { name: "结果" }));
      currentFile = "/out/own.mzML";
    }
    await screen.findByTestId(`output-item-${currentFile}`);
    await act(async () => release({ nodes: [FIXED_RUN] }));
    await settle();
    expect(screen.getByTestId(`output-item-${currentFile}`)).toBeInTheDocument();
    expect(screen.queryByTestId(`output-item-${FIXED_PATH}`)).toBeNull();
    expect(requestedNodeIds(fetchMock, "node-artifacts")).not.toContain("fixed-origin");
  });

  it.each(["missing", "failed", "wrong node"] as const)("shows no substitute result when the pinned source is %s", async (failure) => {
    const { fetchMock } = pinnedBackend({ ownUpstream: true, nodes: { "fixed-origin": null } });
    const guarded = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input) === "/api/nodes?node_ids=fixed-origin") {
        if (failure === "failed") return new Response("read failed", { status: 500 });
        if (failure === "wrong node") return new Response(JSON.stringify({ nodes: [{ ...FIXED_RUN, node_id: "unrelated" }] }));
      }
      return fetchMock(input, init);
    });
    vi.stubGlobal("fetch", guarded);
    render(<WorkbenchPanel threadId="t1" />);
    await open("A", "结果");
    await waitFor(() => expect(guarded.mock.calls.some(([url]) => String(url) === "/api/nodes?node_ids=fixed-origin")).toBe(true));
    await settle();
    expect(screen.getByTestId("outputs-empty")).toBeInTheDocument();
    expect(screen.queryByTestId("open-in-viewer")).toBeNull();
    expect(requestedNodeIds(fetchMock, "node-output")).toHaveLength(0);
  });
});

describe("WorkbenchPanel inspector", () => {
  it("offers the four sections in the design's order, opening on 概览", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-B"));

    await waitFor(() =>
      expect(
        [...document.querySelectorAll(".bu-inspector__tab")].map((el) => el.textContent),
      ).toEqual(["概览", "参数", "运行", "结果"]),
    );
    expect(screen.getByRole("tab", { name: "概览" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByTestId("inputs-section")).toBeInTheDocument();
  });

  it("概览: lists what the run resolved, by role, and where each came from", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "概览");

    const spectra = await screen.findByTestId("input-row-spectra");
    expect(spectra).toHaveTextContent("A.mzML");
    expect(spectra).toHaveTextContent("msconvert");
    // B18: the anchor is the backend's stable id; what the reader sees is the
    // dictionary's wording for it.
    expect(spectra).toHaveTextContent("谱图");

    // A param injection has no edge on the canvas, so the row has to say so.
    const database = screen.getByTestId("input-row-database");
    expect(database).toHaveTextContent("td.fasta");
    expect(database).toHaveTextContent("搜索库");
    expect(database).toHaveTextContent("参数注入");
  });

  // A group that mixes kinds (mzML + FASTA) comes back with role null. It still
  // needs a label and an anchor.
  it("概览: labels a role-less group and anchors it as input-row-unknown", async () => {
    stubBackend({
      ...STATUS,
      B: {
        ...STATUS.B,
        resolved_inputs: [{
          files: ["/out/A.mzML", "/db/td.fasta"], source_step_id: "A",
          source_tool: "msconvert", wiring: "edge", role: null,
        }],
      },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "概览");

    const row = await screen.findByTestId("input-row-unknown");
    expect(row).toHaveTextContent("输入");
  });

  // Threads recorded before the backend switched to English ids still carry a
  // Chinese role. Nothing translates it — it is shown as it was written.
  it("概览: shows a role the dictionary does not know exactly as it arrived", async () => {
    stubBackend({
      ...STATUS,
      B: {
        ...STATUS.B,
        resolved_inputs: [{
          files: ["/out/A.mzML"], source_step_id: "A", source_tool: "msconvert",
          wiring: "edge", role: "谱图",
        }],
      },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "概览");

    const legacy = await screen.findByTestId("input-row-谱图");
    expect(legacy).toHaveTextContent("谱图");
  });

  it("运行: tails the last run's log", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "运行");

    await waitFor(() =>
      expect(screen.getByTestId("logs-section")).toHaveTextContent("toppic done"),
    );
  });

  it("结果: lists the claimed products and shows one through its type's viewer", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "结果");

    const section = await screen.findByTestId("outputs-section");
    expect(section).toHaveTextContent("psm.tsv");
    expect(section).toHaveTextContent("workdir");

    fireEvent.click(screen.getByTestId("output-item-/out/psm.tsv"));

    // psm_tsv's viewer is the table preview with the run's facts above it.
    await waitFor(() => expect(screen.getByTestId("bu-output-pre")).toHaveTextContent("Prsm ID"));
    expect(screen.getByTestId("facts-psm")).toHaveTextContent("1200");
  });

  it("结果: a directory product lists its entries instead of previewing it", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "结果");

    fireEvent.click(await screen.findByTestId("output-item-/out/workdir"));

    const entries = await screen.findByTestId("output-entries");
    expect(entries).toHaveTextContent("interact.pep.xml");
    expect(entries).toHaveTextContent("sub");
  });

  // The viewer renders TopPIC / DIA-NN / msconvert products and nothing else,
  // so the button only exists where it can work. Which directory gets handed
  // over, and what happens if the layout turns out not to fit, is the
  // backend's call — the button carries one node id and opens what comes back.
  it("结果: a TopPIC step offers to open its result in the viewer", async () => {
    stubBackend();
    const opened = vi.fn();
    vi.stubGlobal("open", opened);
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "结果");

    fireEvent.click(await screen.findByTestId("open-in-viewer"));

    await waitFor(() =>
      expect(opened).toHaveBeenCalledWith(
        "https://viewer.example.org/datasets/node-node-B", "_blank", "noopener"),
    );
  });

  // Phase 4: with a declaration from /node-artifacts the button follows it, not
  // the tool's name.
  it("结果: the button follows the declared viewers, not the tool name", async () => {
    stubBackend(STATUS, {
      "node-B": declared("/out/psm.tsv", [
        { id: "viewer-td", available: false },
        { id: "table", available: true },
      ]),
      "node-A": declared("/out/A.mzML", [
        { id: "viewer-td", available: true },
        { id: "table", available: true },
      ]),
    });
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "结果");
    await screen.findByTestId("output-item-/out/psm.tsv");
    await waitFor(() => expect(requestedUrl("/api/node-artifacts?node_id=node-B")).toBe(true));
    await settle();
    expect(screen.queryByTestId("open-in-viewer")).toBeNull(); // toppic, but declared unavailable

    cleanup();
    stubBackend(STATUS, { "node-A": declared("/out/A.mzML", [{ id: "viewer-td", available: true }]) });
    render(<WorkbenchPanel threadId="t1" />);
    await open("A", "结果");
    expect(await screen.findByTestId("open-in-viewer")).toBeInTheDocument(); // msconvert, declared available
  });

  it("结果: a product whose first declared viewer is viewer-td shows it with one button and one set of facts", async () => {
    stubBackend(STATUS, {
      "node-B": declared("/out/psm.tsv", [
        { id: "viewer-td", available: true },
        { id: "facts_table", available: true },
        { id: "table", available: true },
      ]),
    });
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "结果");
    await screen.findByTestId("output-item-/out/psm.tsv");
    await waitFor(() => expect(requestedUrl("/api/node-artifacts?node_id=node-B")).toBe(true));
    fireEvent.click(screen.getByTestId("output-item-/out/psm.tsv"));

    await waitFor(() => expect(screen.getByTestId("bu-output-pre")).toHaveTextContent("Prsm ID"));
    expect(screen.getAllByTestId("open-in-viewer")).toHaveLength(1);
    expect(screen.getAllByTestId("facts-psm")).toHaveLength(1);
  });

  it("结果: a failed declaration request says so and can be retried", async () => {
    stubBackend(STATUS, {
      "node-A": declared("/out/A.mzML", [{ id: "viewer-td", available: true }]),
    });
    const base = globalThis.fetch as unknown as (i: RequestInfo | URL, n?: RequestInit) => Promise<Response>;
    let failures = 1;
    vi.stubGlobal("fetch", vi.fn(async (i: RequestInfo | URL, n?: RequestInit) => {
      if (String(i).includes("/api/node-artifacts") && failures-- > 0) return new Response("x", { status: 500 });
      return base(i, n);
    }));
    render(<WorkbenchPanel threadId="t1" />);
    await open("A", "结果");
    const note = await screen.findByTestId("outputs-decl-failed");
    expect(note).toHaveTextContent("未能读取查看器声明");

    fireEvent.click(screen.getByTestId("outputs-decl-retry"));
    await waitFor(() => expect(screen.queryByTestId("outputs-decl-failed")).toBeNull());
    expect(await screen.findByTestId("open-in-viewer")).toBeInTheDocument();
  });

  it("结果: a step whose products have no viewer offers no button", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await open("D", "结果");

    await screen.findByTestId("outputs-section");
    expect(screen.queryByTestId("open-in-viewer")).toBeNull();
  });

  it("概览: names the step and the run each input came from", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "概览");

    const fromA = await screen.findByTestId("lineage-row-A");
    expect(fromA).toHaveTextContent("msconvert");
    expect(fromA).toHaveTextContent("node-A");

    const fromD = screen.getByTestId("lineage-row-D");
    expect(fromD).toHaveTextContent("philosopher-database");
    expect(fromD).toHaveTextContent("node-D");
  });

  it("运行: lists that step's runs", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "运行");

    expect(await screen.findByTestId("run-row-node-B")).toHaveTextContent("已完成");
  });

  it("结果: shows the numbers the run reported", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "结果");

    expect(await screen.findByTestId("facts-psm")).toHaveTextContent("1200");
  });

  it("says nothing is there yet for a step that has never run", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);

    for (const [label, testid] of [
      ["概览", "inputs-empty"],
      ["运行", "logs-empty"],
      ["结果", "outputs-empty"],
      ["概览", "lineage-empty"],
    ] as const) {
      await open("E", label);
      expect(await screen.findByTestId(testid)).toBeInTheDocument();
    }
  });

  it("keeps each section's body to itself, with both parts of a section together", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await open("B", "概览");

    expect(screen.getByTestId("inputs-section")).toBeInTheDocument();
    expect(screen.getByTestId("lineage-section")).toBeInTheDocument();
    expect(screen.queryByTestId("outputs-section")).toBeNull();
    expect(screen.queryByTestId("params-section")).toBeNull();

    fireEvent.click(screen.getByRole("tab", { name: "结果" }));
    await screen.findByTestId("outputs-section");
    expect(await screen.findByTestId("facts-section")).toBeInTheDocument();
    expect(screen.queryByTestId("inputs-section")).toBeNull();

    fireEvent.click(screen.getByRole("tab", { name: "运行" }));
    await screen.findByTestId("logs-section");
    expect(await screen.findByTestId("runs-section")).toBeInTheDocument();
    expect(screen.queryByTestId("outputs-section")).toBeNull();
  });

  it("moves between sections with the arrow keys, wrapping at the ends", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-B"));
    const first = await screen.findByRole("tab", { name: "概览" });

    fireEvent.keyDown(first, { key: "ArrowRight" });
    expect(screen.getByRole("tab", { name: "参数" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "参数" })).toHaveFocus();
    fireEvent.keyDown(screen.getByRole("tab", { name: "参数" }), { key: "ArrowLeft" });
    fireEvent.keyDown(screen.getByRole("tab", { name: "概览" }), { key: "ArrowLeft" });
    expect(screen.getByRole("tab", { name: "结果" })).toHaveAttribute("aria-selected", "true");
    fireEvent.keyDown(screen.getByRole("tab", { name: "结果" }), { key: "Home" });
    expect(screen.getByRole("tab", { name: "概览" })).toHaveAttribute("aria-selected", "true");
    // Only the active tab is in the Tab order.
    expect(screen.getByRole("tab", { name: "运行" })).toHaveAttribute("tabindex", "-1");
  });
});


/** P5-W2: the steps this window has selected in a tab (window-local, sessionStorage per thread; never written). */
const windowSelection = (thread: string, tab: string): string[] =>
  (JSON.parse(window.sessionStorage.getItem(`wb.view.${thread}`) ?? "{}").sel ?? {})[tab] ?? [];

describe("WorkbenchPanel inspector overview", () => {
  it("lists upstream and downstream steps that select their step when clicked", async () => {
    const { saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-A"));

    const down = await screen.findByTestId("downstream-B");
    expect(down).toHaveTextContent("L:toppic");
    fireEvent.click(down);
    const tabId = saved().tabs[0].tab_id;
    await waitFor(() => expect(windowSelection("t1", tabId)).toEqual(["B"]));
    fireEvent.click(await screen.findByTestId("upstream-A"));
    await waitFor(() => expect(windowSelection("t1", tabId)).toEqual(["A"]));
    expect(saved().tabs[0].selection).toEqual([]); // P5-W2: the selection is not written
  });

  it("says a run recorded no inputs rather than that the step never ran", async () => {
    stubBackend({ ...STATUS, A: { ...STATUS.A, resolved_inputs: [] } });
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-A"));

    expect(await screen.findByTestId("inputs-empty")).toHaveTextContent("上次运行未记录");
    expect(screen.getByTestId("lineage-empty")).toHaveTextContent("上次运行未记录");
  });
});

describe("WorkbenchPanel inspector head", () => {
  it("shows the step's state, when it last ran and for how long", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-A"));

    expect(await screen.findByTestId("nd-status")).toHaveTextContent("已完成");
    // Beijing time, and the duration in words.
    await waitFor(() => expect(screen.getByTestId("nd-run-meta")).toHaveTextContent("09-12 16:30:00"));
    expect(screen.getByTestId("nd-run-meta")).toHaveTextContent("用时 11 分 34 秒");
    expect(screen.getByTestId("nd-verdict")).toHaveTextContent("产出 1 个文件");
  });

  it("puts a failed run's error message in the head, with the way to its log", async () => {
    stubBackend({
      ...STATUS,
      B: {
        ...STATUS.B, status: "FAILED", output_files: [],
        error_code: "TOOL_EXIT_NONZERO",
        error_message: "TopPIC 以退出码 1 结束：OutOfMemoryError",
      },
    });
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-B"));

    const verdict = await screen.findByTestId("nd-verdict");
    await waitFor(() => expect(verdict).toHaveTextContent("OutOfMemoryError"));
    expect(screen.getByTestId("nd-status")).toHaveTextContent("失败");
    fireEvent.click(within(verdict).getByRole("button", { name: "查看日志" }));
    expect(screen.getByRole("tab", { name: "运行" })).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByTestId("logs-section")).toBeInTheDocument();
  });

  it("says what a step still needs and takes the reader to where it is chosen", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-D"));
    fireEvent.click(await screen.findByRole("tab", { name: "参数" }));

    const verdict = await screen.findByTestId("nd-verdict");
    expect(verdict).toHaveAttribute("data-kind", "needs");
    fireEvent.click(within(verdict).getByRole("button", { name: "去选择" }));
    expect(await screen.findByTestId("inputs-section")).toBeInTheDocument();
  });

  it("says a never-run step has not run, with nothing to conclude yet", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await screen.findByTestId("wb-node-E"));

    expect(await screen.findByTestId("nd-status")).toHaveTextContent("未运行");
    expect(screen.queryByTestId("nd-run-meta")).toBeNull();
  });
});

describe("WorkbenchPanel inspector, without a selection", () => {
  it("shows no inspector at all", async () => {
    stubBackend();
    const { container } = render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-B");

    expect(container.querySelector(".bu-inspector")).toBeNull();
    expect(within(container).queryByTestId("inputs-section")).toBeNull();
  });
});
