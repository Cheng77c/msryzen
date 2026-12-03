// Pinning a version and forking a step (C2b Tasks 3 & 4)
// as the panel wires them together.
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

// The stub surfaces the badge sets the panel computes, so the assertions can
// stay on "which steps are marked" rather than on X6 internals.
vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    {
      steps, onNodeClick, pinnedSteps,
    }: {
      steps: { step_id: string; tool: string }[];
      onNodeClick: (id: string) => void;
      pinnedSteps?: ReadonlySet<string>;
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
            "data-pinned": pinnedSteps?.has(s.step_id) ? "true" : "false",
            onClick: () => onNodeClick(s.step_id),
          },
          s.tool,
        ),
      ),
    );
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

function tool(name: string, family: string[]): RegistryTool {
  return {
    name, label: `L:${name}`, summary: `about ${name}`, family, version: "1",
    origin: "builtin", available: true, unavailable_reason: null,
    multi_parent: "single", inputs: [], outputs: [],
  };
}

const TOOLS = [tool("msconvert", ["bottom-up"]), tool("topfd", ["top-down"])];

/** A→B→C, where A and C are what their runs used and B's params no longer
 *  match its own run. `raw` is the tab's dataset — A is a root step, so it is
 *  what A reads; the FASTA is a tab dataset too, and C reads it. */
function doc(
  raw: string[] = ["/data/x.raw"],
  paramsOf: Record<string, Record<string, unknown>> = {},
): GraphDocV3 {
  const tab: GraphTab = {
    tab_id: "t1", panel: "bottom-up", title: "Pin me", origin: "user",
    steps: [
      { step_id: "A", tool: "msconvert", params: paramsOf.A ?? { threads: 4 } },
      { step_id: "B", tool: "topfd", params: { max_charge: 20 } },
      { step_id: "C", tool: "topfd", params: paramsOf.C ?? { max_charge: 30 } },
    ],
    edges: [{ from: "A", to: "B" }, { from: "B", to: "C" }],
    positions: {}, runs: [], selection: [], raw_paths: raw,
    fasta_path: "/db/decoys.fasta",
  };
  return {
    schema_version: 3, active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [tab], updated_at: "u0",
  };
}

const A_RUNS = [{
  node_id: "node-A2", status: "COMPLETED",
  submitted_at: "2026-09-02T08:30:00Z", finished_at: "2026-09-02T08:41:00Z",
  duration_seconds: 660, output_files: ["/out/A2.mzML"], params: { threads: 4 },
}, {
  node_id: "node-A1", status: "COMPLETED",
  submitted_at: "2026-09-01T08:30:00Z", finished_at: "2026-09-01T08:40:00Z",
  duration_seconds: 600, output_files: ["/out/A1.mzML"], params: { threads: 4 },
}];

/** Latest node per step, as /dag-tab-status reports it. A root step's run
 *  records the tab dataset it was fed (wiring=exposure) — dag_runner hands the
 *  workflow's raw files to every root — so A's record is not empty.
 *
 *  A step also writes more than the next one reads (A's .pin beside its .mzML,
 *  as MSFragger writes .pin beside .pepXML) and reads files the workflow
 *  supplied rather than an edge (C's library, as philosopher-report reads the
 *  FASTA): neither is an edit, and both used to read as one. */
const STATUS = {
  A: {
    node_id: "node-A2", status: "COMPLETED",
    output_files: ["/out/A2.mzML", "/out/A2.pin"],
    resolved_inputs: [{
      files: ["/data/x.raw"], source_step_id: null, source_tool: null,
      wiring: "exposure", role: "spectra",
    }],
  },
  B: {
    node_id: "node-B1", status: "COMPLETED",
    output_files: ["/out/B1.msalign", "/out/B1.pin"],
    resolved_inputs: [{
      files: ["/out/A2.mzML"], source_step_id: "A", source_tool: "msconvert",
      wiring: "edge", role: "spectra",
    }],
  },
  C: {
    node_id: "node-C1", status: "COMPLETED",
    output_files: ["/out/C1.tsv"],
    resolved_inputs: [{
      files: ["/out/B1.msalign"], source_step_id: "B", source_tool: "topfd",
      wiring: "edge", role: "msalign",
    }, {
      files: ["/db/decoys.fasta"], source_step_id: null, source_tool: null,
      wiring: "exposure", role: "database",
    }],
  },
};

/** What those nodes ran with — B's recorded params differ from the canvas. */
const NODE_PARAMS: Record<string, Record<string, unknown>> = {
  "node-A2": { threads: 4 },
  "node-B1": { max_charge: 30 },
  "node-C1": { max_charge: 30 },
};

function stubBackend(
  raw?: string[],
  over: {
    status?: Record<string, unknown>;
    nodeParams?: Record<string, Record<string, unknown>>;
    stepParams?: Record<string, Record<string, unknown>>;
  } = {},
) {
  let stored = doc(raw, over.stepParams);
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
    if (url.includes("/dag-tab-runs/steps/A")) return ok({ runs: A_RUNS });
    if (url.includes("/dag-tab-runs/steps/")) return ok({ runs: [] });
    if (url.includes("/dag-tab-status")) return ok({ steps: over.status ?? STATUS, rev: "r1" });
    if (url.includes("/api/nodes")) {
      const ids = new URL(url, "http://x").searchParams.get("node_ids") ?? "";
      return ok({
        nodes: ids.split(",").filter(Boolean).map((id) => ({
          node_id: id, params: (over.nodeParams ?? NODE_PARAMS)[id] ?? {}, metadata: {},
        })),
      });
    }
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

function stepIn(document_: GraphDocV3, stepId: string) {
  return document_.tabs[0].steps.find((s) => s.step_id === stepId) as
    | (Record<string, unknown> & { step_id: string })
    | undefined;
}

/** Select a step and open its 运行 section, where the run history lives. */
async function openRuns(stepId: string) {
  fireEvent.click(await screen.findByTestId(`wb-node-${stepId}`));
  fireEvent.click(await screen.findByRole("tab", { name: "运行" }));
}

function submitBodies(fetchMock: ReturnType<typeof vi.fn>): Record<string, unknown>[] {
  return fetchMock.mock.calls
    .filter(([u]) => String(u).includes("/dag/submit"))
    .map(([, i]) => JSON.parse(String((i as RequestInit).body)));
}

beforeEach(() => {
  vi.unstubAllGlobals();
});

afterEach(() => {
  cleanup();
  resetToolRegistry();
});

describe("WorkbenchPanel pinning and forking", () => {
  it("pins a run into the graph document, and unpins it again", async () => {
    const { saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);

    await openRuns("A");
    fireEvent.click(await screen.findByTestId("run-pin-node-A1"));

    await waitFor(() =>
      expect(stepIn(saved(), "A")!.pinned_run).toEqual({
        node_id: "node-A1", output_files: ["/out/A1.mzML"],
      }),
    );
    // The card says so.
    await waitFor(() =>
      expect(screen.getByTestId("wb-node-A")).toHaveAttribute("data-pinned", "true"),
    );

    fireEvent.click(await screen.findByTestId("run-pin-node-A1"));
    await waitFor(() => expect(stepIn(saved(), "A")!.pinned_run).toBeUndefined());
  });

  it("feeds the pinned products to a downstream run instead of the newest ones", async () => {
    const { fetchMock, saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);

    await openRuns("A");
    fireEvent.click(await screen.findByTestId("run-pin-node-A1"));
    await waitFor(() => expect(stepIn(saved(), "A")!.pinned_run).toBeTruthy());

    fireEvent.click(screen.getByTestId("wb-node-B"));
    fireEvent.click(screen.getByRole("button", { name: "选择运行范围" }));
    fireEvent.click(await screen.findByRole("menuitem", { name: "从此步运行" }));

    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(1));
    expect(submitBodies(fetchMock)[0]).toMatchObject({
      target_step_id: "B",
      scope: "forward",
      // A's pinned run, not its latest (/out/A2.mzML).
      seed_overrides: { B: ["/out/A1.mzML"] },
    });
  });

  it("forks the selected step onto the same upstream under a new id", async () => {
    const { saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);

    fireEvent.click(await screen.findByTestId("wb-node-B"));
    fireEvent.click(await screen.findByRole("button", { name: "复制此步" }));

    await waitFor(() => expect(saved().tabs[0].steps).toHaveLength(4));
    const forked = saved().tabs[0].steps.find(
      (s) => !["A", "B", "C"].includes(s.step_id),
    )!;
    expect(forked.tool).toBe("topfd");
    expect(saved().tabs[0].edges).toContainEqual({
      from: "A", to: forked.step_id,
    });
  });
});
