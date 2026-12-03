// P0-9: a failing run, a fanned-out step, a failing status poll and an
// unreadable graph document each have to be visible in the workbench.
import { cleanup, fireEvent, render, screen, waitFor, act } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { WorkbenchPanel } from "./WorkbenchPanel";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  type Run = { status: string; error_message?: string | null; shards?: { done: number; total: number } | null };
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    { steps, nodeStatusByStep, onNodeClick }: {
      steps: { step_id: string; tool: string }[];
      nodeStatusByStep: Map<string, Run>;
      onNodeClick: (id: string) => void;
    },
    ref,
  ) {
    useImperativeHandle(ref, () => ({
      clientToLocal: (x: number, y: number) => ({ x, y }), fit: () => {}, applyPositions: () => 0,
    }));
    return createElement("div", null, steps.map((s) => {
      const r = nodeStatusByStep.get(s.step_id);
      return createElement("div", {
        key: s.step_id,
        "data-testid": `wb-node-${s.step_id}`,
        "data-status": r?.status ?? "",
        "data-shards": r?.shards ? `${r.shards.done}/${r.shards.total}` : "",
        "data-error": r?.error_message ?? "",
        onClick: () => onNodeClick(s.step_id),
      }, s.tool);
    }));
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

const tool = (name: string): RegistryTool => ({
  name, label: `L:${name}`, summary: `about ${name}`, family: ["bottom-up"], version: "1",
  origin: "builtin", available: true, unavailable_reason: null,
  multi_parent: "single", inputs: [], outputs: [],
});

function doc(): GraphDocV3 {
  const tab: GraphTab = {
    tab_id: "t1", panel: "bottom-up", title: "Fan", origin: "user",
    steps: [{ step_id: "A", tool: "msconvert" }, { step_id: "B", tool: "topfd" }],
    edges: [{ from: "A", to: "B" }], positions: {}, runs: [], selection: [],
    raw_paths: ["/data/x.raw", "/data/db.fasta"],
  };
  return { schema_version: 3, active_tab_id: "t1", panel_active: { "top-down": null, "bottom-up": "t1" }, tabs: [tab], updated_at: "u0" };
}

type Row = { node_id: string; status: string; error_code?: string; error_message?: string | null; output_files?: string[]; resolved_inputs?: unknown[] };
const row = (node_id: string, status: string, error_message: string | null = null, error_code?: string): Row =>
  ({ node_id, status, error_code, error_message, output_files: [], resolved_inputs: [] });

function stub(opts: { steps?: Record<string, Row>; statusFails?: boolean; graphGet?: () => Response } = {}) {
  const ok = (body: unknown) => ({ ok: true, status: 200, json: async () => body }) as Response;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: [tool("msconvert"), tool("topfd")], invalid: [] });
    if (url.includes("/graph-docs")) {
      if (init?.method === "PUT") return ok({ ok: true, updated_at: "u1", version: 2 });
      return opts.graphGet ? opts.graphGet() : ok({ doc: doc(), version: 1 });
    }
    if (url.includes("/dag-tab-status")) {
      return opts.statusFails ? ({ ok: false, status: 500, json: async () => ({}) } as Response) : ok({ steps: opts.steps ?? {}, rev: "r1" });
    }
    if (/\/api\/dag-tab-runs(\?|$)/.test(url)) return ok({ runs: [{ run_id: "r1", job_group_id: "jg-fan", finished_at: null }] });
    if (/\/api\/dag\/runs\/[^/]+\/cancel$/.test(url)) return ok({ ok: true, job_group_id: "jg-fan", nodes_cancelled: ["nx", "ny", "nz"], task_cancelled: true });
    if (/\/api\/nodes\/[^/]+\/cancel$/.test(url)) return ok({ status: "CANCEL_REQUESTED" });
    if (url.includes("/dag-tab-runs/steps")) return ok({ runs: [] });
    if (url.includes("/api/nodes")) return ok({ nodes: [] });
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("WorkbenchPanel makes failures visible", () => {
  beforeEach(() => vi.unstubAllGlobals());
  afterEach(() => { cleanup(); resetToolRegistry(); });

  it("a fanned-out step reads 失败 · 2/3 on the canvas and in the inspector, with each failure's reason", async () => {
    stub({ steps: {
      A: row("nA", "COMPLETED"),
      "B[x]": row("nx", "COMPLETED"),
      "B[y]": row("ny", "FAILED", "topfd exited with code 3\nlog tail ...", "TOOL_EXIT"),
      "B[z]": row("nz", "COMPLETED"),
    } });
    render(<WorkbenchPanel threadId="t1" />);
    const node = await screen.findByTestId("wb-node-B");
    await waitFor(() => expect(node).toHaveAttribute("data-status", "FAILED"));
    expect(node).toHaveAttribute("data-shards", "2/3");
    expect(node.getAttribute("data-error")).toContain("topfd exited with code 3");

    fireEvent.click(node);
    await waitFor(() => expect(screen.getByTestId("nd-status")).toHaveTextContent("失败 · 2/3"));
    fireEvent.click(await screen.findByRole("tab", { name: "运行" }));
    expect(await screen.findByTestId("failure-section")).toHaveTextContent("topfd exited with code 3");
    expect(screen.getByTestId("failure-section")).toHaveTextContent("分片 y");
  });

  it("stop cancels the whole run of a running fanned-out step with one request (the backend stops every shard)", async () => {
    const fetchMock = stub({ steps: {
      "B[x]": row("nx", "RUNNING"), "B[y]": row("ny", "RUNNING"), "B[z]": row("nz", "PENDING"),
    } });
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-B");
    const stop = await screen.findByTestId("wb-stop");
    vi.spyOn(window, "confirm").mockReturnValue(true);
    fireEvent.click(stop);
    await waitFor(() =>
      expect(fetchMock.mock.calls.filter(([u]) => String(u).includes("/cancel")).map(([u]) => String(u))).toEqual([
        "/api/dag/runs/jg-fan/cancel",
      ]),
    );
  });

  it("marks the status as possibly out of date when the poll keeps failing", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval", "setTimeout", "clearTimeout"] });
    try {
      stub({ statusFails: true });
      render(<WorkbenchPanel threadId="t1" />);
      await act(async () => { await vi.advanceTimersByTimeAsync(4000); });
      expect(screen.getByTestId("wb-status-stale")).toHaveTextContent("状态可能过期");
    } finally {
      vi.useRealTimers();
    }
  });

  it("an unreadable graph document shows an error and a retry, not an empty canvas", async () => {
    let healthy = false;
    const fetchMock = stub({
      graphGet: () => healthy
        ? ({ ok: true, status: 200, json: async () => ({ doc: doc(), version: 1 }) } as Response)
        : ({ ok: false, status: 500, json: async () => ({}) } as Response),
    });
    render(<WorkbenchPanel threadId="t1" />);
    expect(await screen.findByTestId("wb-load-error")).toHaveTextContent("读取流程文档失败");
    expect(screen.queryByTestId("wb-canvas-empty")).toBeNull();
    expect(fetchMock.mock.calls.filter(([, i]) => (i as RequestInit | undefined)?.method === "PUT")).toHaveLength(0);

    healthy = true;
    fireEvent.click(screen.getByTestId("wb-load-retry"));
    await screen.findByTestId("wb-node-A");
    expect(screen.queryByTestId("wb-load-error")).toBeNull();
  });
});
