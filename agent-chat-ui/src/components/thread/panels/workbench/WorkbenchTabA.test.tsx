// tab-session-naming-a (front end): the new state dots with their hover text, and the empty
// workbench's outcome entries. The back end is stubbed with the §2.4 / §3 shapes.
import { cleanup, render, screen, waitFor, fireEvent } from "@testing-library/react";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { WorkbenchPanel } from "./WorkbenchPanel";

beforeAll(() => setDefaultGraphDocChannel("put"));
afterAll(() => setDefaultGraphDocChannel("patch"));

vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(_p: unknown, ref) {
    useImperativeHandle(ref, () => ({ clientToLocal: (x: number, y: number) => ({ x, y }), fit: () => {}, applyPositions: () => 0 }));
    return createElement("div");
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

const tool = (name: string): RegistryTool => ({
  name, label: `L:${name}`, summary: "", family: ["analysis"], version: "1", origin: "builtin",
  available: true, unavailable_reason: null, multi_parent: "single", inputs: [], outputs: [],
});

const makeTab = (id: string, title: string, steps: { step_id: string; tool: string }[] = []): GraphTab => ({
  tab_id: id, panel: "bottom-up", title, origin: "user", steps, edges: [], positions: {}, runs: [],
  selection: [], raw_paths: [],
}) as unknown as GraphTab;

const docOf = (tabs: GraphTab[], active: string): GraphDocV3 => ({
  schema_version: 3, active_tab_id: active, panel_active: { "top-down": null, "bottom-up": active }, tabs, updated_at: "u0",
}) as GraphDocV3;

const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;

function stub(doc: GraphDocV3, status: (tabId: string) => unknown, extra: Record<string, unknown> = {}) {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: [tool("spectrum-qc")], invalid: [] });
    if (url.includes("/graph-docs")) return init?.method === "PUT" ? ok({ ok: true, updated_at: "u1" }) : ok({ doc });
    if (url.includes("dag-tab-status")) return ok(status(new URL(url, "http://x").searchParams.get("tab_id") ?? ""));
    for (const [part, body] of Object.entries(extra)) if (url.includes(part)) return ok(body);
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  }));
}

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

const dotOf = (tabId: string) =>
  document.querySelector(`[data-tab-id="${tabId}"] .wb-dot`) as HTMLElement | null;

const summary = (over: object) => ({
  run_index: 2, run_count: 2, status: "completed", finished_at: new Date(2026, 10, 9, 12, 15).toISOString(),
  steps_total: 1, steps_completed: 1, steps_failed: 0, first_failure: null, modified_since_run: false, ...over,
});
const step = (id: string) => [{ step_id: id, tool: "spectrum-qc" }];

describe("state dots from run_summary", () => {
  const byTab: Record<string, unknown> = {
    g1: { steps: { a: { status: "FAILED", node_id: "n1" } }, tab_state: "failed",
          run_summary: summary({ status: "failed", steps_completed: 0, steps_failed: 1,
            first_failure: { step_id: "a", label: "X!Tandem", error_code: "NON_ZERO_EXIT", reason: "Fatal error: bad codec" } }) },
    g2: { steps: {}, run_summary: summary({ status: "completed" }) },
    g3: { steps: {}, run_summary: summary({ status: "not_run", run_index: 0, run_count: 0, finished_at: null, steps_completed: 0 }) },
    g4: { steps: {}, run_summary: summary({ status: "completed", modified_since_run: true }) },
    g5: { steps: {} },
  };
  const tabs = [
    makeTab("g1", "Graph 1", step("a")), makeTab("g2", "Graph 2", step("b")),
    makeTab("g3", "Graph 3", step("c")), makeTab("g4", "Graph 4", step("d")),
  ];

  it("failed: the active graph's dot says where and why; others get completed, not run, modified", async () => {
    stub(docOf(tabs, "g1"), (id) => byTab[id] ?? { steps: {} });
    render(<WorkbenchPanel threadId="t1" />);
    await waitFor(() => expect(dotOf("g1")?.getAttribute("data-state")).toBe("failed"));
    expect(dotOf("g1")!.getAttribute("title")).toBe(
      "第 2 次运行失败 · 失败于「X!Tandem」：退出码非零（Fatal error: bad codec）",
    );
    await waitFor(() => expect(dotOf("g2")?.getAttribute("data-state")).toBe("completed"));
    expect(dotOf("g2")!.getAttribute("title")).toBe("最近一次运行已完成 · 12:15");
    await waitFor(() => expect(dotOf("g3")?.getAttribute("data-state")).toBe("notRun"));
    expect(dotOf("g3")!.getAttribute("title")).toBe("尚未运行");
    await waitFor(() => expect(dotOf("g4")?.getAttribute("data-state")).toBe("modified"));
    expect(dotOf("g4")!.getAttribute("aria-label")).toBe("已修改，未重新运行");
  });

  it("an older back end (no run_summary): none of the new dots appear", async () => {
    stub(docOf(tabs, "g1"), () => ({ steps: {} }));
    render(<WorkbenchPanel threadId="t1" />);
    await waitFor(() => expect(document.querySelectorAll('[role="tab"]').length).toBe(4));
    await new Promise((r) => setTimeout(r, 80));
    for (const id of ["g1", "g2", "g3", "g4"]) expect(dotOf(id)).toBeNull();
  });

  it("shows a failed step without a run number when no run was recorded", async () => {
    stub(docOf(tabs, "g1"), (id) => id === "g1" ? {
      steps: { a: { status: "FAILED", node_id: "n1" } }, tab_state: "failed",
      run_summary: summary({ status: "failed", run_index: 0, run_count: 0, steps_failed: 1,
        first_failure: { step_id: "a", label: "X!Tandem", error_code: "NON_ZERO_EXIT", reason: "bad codec" } }),
    } : byTab[id] ?? { steps: {} });
    render(<WorkbenchPanel threadId="t1" />);
    await waitFor(() => expect(dotOf("g1")?.getAttribute("data-state")).toBe("failed"));
    expect(dotOf("g1")!.getAttribute("title")).toBe(
      "运行失败 · 失败于「X!Tandem」：退出码非零（bad codec）",
    );
  });
});

describe("empty workbench: outcome entries", () => {
  const sweeps = { runs: [
    { run_id: "r1", thread_id: "th", state: "COMPLETED", created_at: "2026-11-09T01:00:00Z", started_at: null, finished_at: new Date(2026, 10, 9, 14, 12).toISOString() },
    { run_id: "r0", thread_id: "th", state: "ABORTED", created_at: "2026-11-08T01:00:00Z", started_at: null, finished_at: null },
  ] };
  const outputs = { outputs: [
    { title: "analysis_report.html", type: "html", path: "/w/analysis_report.html", version: 2, updated_at: new Date(2026, 10, 9, 15, 0).toISOString() },
  ] };

  it("shows both entries and jumps to the existing panels", async () => {
    stub(docOf([makeTab("t1", "Untitled-1")], "t1"), () => ({ steps: {} }), { autosearch: sweeps, "thread-outputs": outputs });
    const onOpenDock = vi.fn();
    render(<WorkbenchPanel threadId="th" onOpenDock={onOpenDock} />);
    const box = await screen.findByTestId("wb-outcomes-empty");
    expect(box).toHaveTextContent("本会话没有使用工作流。分析结果：");
    expect(screen.getByTestId("wb-outcomes-sweeps")).toHaveTextContent("AutoSearch 运行 2 次（最近一次：已完成 · 14:12）");
    expect(screen.getByTestId("wb-outcomes-outputs")).toHaveTextContent("报告与产物 1 项（最近：analysis_report.html · 15:00）");
    fireEvent.click(screen.getByRole("button", { name: "打开 AutoSearch 面板" }));
    expect(onOpenDock).toHaveBeenCalledWith("research", { run: "r1" });
    fireEvent.click(screen.getByRole("button", { name: "查看" }));
    expect(onOpenDock).toHaveBeenCalledWith("artifacts");
    expect(screen.queryByTestId("wb-canvas-empty")).toBeNull();
  });

  it("only outputs: the sweep row is absent", async () => {
    stub(docOf([makeTab("t1", "Untitled-1")], "t1"), () => ({ steps: {} }), { "thread-outputs": outputs });
    render(<WorkbenchPanel threadId="th" onOpenDock={vi.fn()} />);
    await screen.findByTestId("wb-outcomes-empty");
    expect(screen.queryByTestId("wb-outcomes-sweeps")).toBeNull();
    expect(screen.getByTestId("wb-outcomes-outputs")).toBeInTheDocument();
  });

  it("shows current-thread runs but excludes unowned and other-thread runs", async () => {
    const mixed = { runs: [
      ...sweeps.runs,
      { ...sweeps.runs[0], run_id: "legacy", thread_id: null, finished_at: new Date(2026, 10, 9, 16, 0).toISOString() },
      { ...sweeps.runs[0], run_id: "other", thread_id: "other", finished_at: new Date(2026, 10, 9, 17, 0).toISOString() },
    ] };
    stub(docOf([makeTab("t1", "Untitled-1")], "t1"), () => ({ steps: {} }), { autosearch: mixed, "thread-outputs": outputs });
    const onOpenDock = vi.fn();
    render(<WorkbenchPanel threadId="th" onOpenDock={onOpenDock} />);
    expect(await screen.findByTestId("wb-outcomes-sweeps")).toHaveTextContent("AutoSearch 运行 2 次（最近一次：已完成 · 14:12）");
    fireEvent.click(screen.getByRole("button", { name: "打开 AutoSearch 面板" }));
    expect(onOpenDock).toHaveBeenCalledWith("research", { run: "r1" });
  });

  it("does not show unowned runs alongside this thread's outputs", async () => {
    const legacy = { runs: [{ ...sweeps.runs[0], thread_id: null }] };
    stub(docOf([makeTab("t1", "Untitled-1")], "t1"), () => ({ steps: {} }), { autosearch: legacy, "thread-outputs": outputs });
    render(<WorkbenchPanel threadId="th" onOpenDock={vi.fn()} />);
    await screen.findByTestId("wb-outcomes-outputs");
    expect(screen.queryByTestId("wb-outcomes-sweeps")).toBeNull();
  });

  it("both empty: the old empty canvas stays", async () => {
    stub(docOf([makeTab("t1", "Untitled-1")], "t1"), () => ({ steps: {} }), { autosearch: { runs: [] }, "thread-outputs": { outputs: [] } });
    render(<WorkbenchPanel threadId="th" onOpenDock={vi.fn()} />);
    await screen.findByTestId("wb-canvas-empty");
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByTestId("wb-outcomes-empty")).toBeNull();
  });

  it("a graph with steps: no outcome entries", async () => {
    stub(docOf([makeTab("t1", "G", step("a"))], "t1"), () => ({ steps: {} }), { autosearch: sweeps, "thread-outputs": outputs });
    render(<WorkbenchPanel threadId="th" onOpenDock={vi.fn()} />);
    await waitFor(() => expect(screen.getAllByRole("tab")).toHaveLength(1));
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByTestId("wb-outcomes-empty")).toBeNull();
  });

  it("the interfaces fail: the old empty canvas stays", async () => {
    stub(docOf([makeTab("t1", "Untitled-1")], "t1"), () => ({ steps: {} }));
    render(<WorkbenchPanel threadId="th" onOpenDock={vi.fn()} />);
    await screen.findByTestId("wb-canvas-empty");
  });
});
