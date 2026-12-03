// P0-6b: closing a graph only marks it; 已关闭的流程 brings it back unchanged;
// a graph the agent creates does not take the canvas; an unusable document is
// explained instead of drawn as an empty canvas.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { SyncNotices } from "./SyncNotices";
import { WorkbenchPanel } from "./WorkbenchPanel";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


vi.mock("sonner", () => {
  const toast = Object.assign(vi.fn(() => "toast-id"), {
    success: vi.fn(), error: vi.fn(), warning: vi.fn(), dismiss: vi.fn(),
  });
  return { toast };
});

vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    { steps, nodeStatusByStep }: { steps: { step_id: string; tool: string }[]; nodeStatusByStep: Map<string, { status: string }> },
    ref,
  ) {
    useImperativeHandle(ref, () => ({ clientToLocal: (x: number, y: number) => ({ x, y }), fit: () => {}, applyPositions: () => 0 }));
    return createElement("div", null, steps.map((s) =>
      createElement("div", { key: s.step_id, "data-testid": `wb-node-${s.step_id}`, "data-status": nodeStatusByStep.get(s.step_id)?.status ?? "" }, s.tool)));
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

const TOOLS: RegistryTool[] = [{
  name: "msconvert", label: "L:msconvert", summary: "x", family: ["convert", "bottom-up"], version: "1",
  origin: "builtin", available: true, unavailable_reason: null, multi_parent: "single", inputs: [], outputs: [],
}];

const tab = (id: string, title: string, stepIds: string[], over: Partial<GraphTab> = {}): GraphTab => ({
  tab_id: id, panel: "bottom-up", title, origin: "user",
  steps: stepIds.map((s) => ({ step_id: s, tool: "msconvert" })),
  edges: [], positions: {}, runs: [{ job_group_id: `jg-${id}`, submitted_at: "2026-10-03T01:00:00Z" }],
  selection: [], raw_paths: ["/data/x.raw"], ...over,
});

const doc = (tabs: GraphTab[], active: string | null, over: Partial<GraphDocV3> = {}): GraphDocV3 => ({
  schema_version: 3, active_tab_id: active, panel_active: { "top-down": null, "bottom-up": active }, tabs, updated_at: "u0", ...over,
});

/** The backend: one stored document (changeable from outside, as the agent would),
 *  and node status per tab, so that a reopened tab can be checked for its run state. */
function stubBackend(initial: GraphDocV3) {
  let stored = initial;
  let rev = 0;
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: TOOLS, invalid: [] });
    if (url.includes("/graph-docs")) {
      if (init?.method === "PUT") {
        stored = { ...(JSON.parse(String(init.body)).doc as GraphDocV3), updated_at: `u${++rev}` };
        return ok({ ok: true, updated_at: stored.updated_at });
      }
      return ok({ doc: stored });
    }
    if (url.includes("/dag-tab-status")) {
      const tabId = new URL(url, "http://x").searchParams.get("tab_id");
      return ok({
        rev: "r1",
        steps: tabId === "a"
          ? { s1: { node_id: "node-a1", status: "COMPLETED", output_files: ["/o/a.mzML"], resolved_inputs: [] } }
          : {},
      });
    }
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  }));
  return { saved: () => stored, serve: (d: GraphDocV3) => { stored = d; } };
}

beforeEach(() => vi.unstubAllGlobals());
afterEach(() => { cleanup(); resetToolRegistry(); });

// What closing and reopening must not change. (The canvas lays a graph out on
// first sight and stores positions and a timestamp; that is not part of it.)
const sameContent = (t: GraphTab) => ({
  tab_id: t.tab_id, title: t.title, origin: t.origin, panel: t.panel,
  steps: t.steps, edges: t.edges, runs: t.runs, raw_paths: t.raw_paths,
});

const closeButton = (name: string) => screen.getByRole("button", { name: `关闭 ${name}` });

describe("closing and reopening a graph", () => {
  it("closes by marking, lists it under 已关闭的流程, and reopens it with nodes, runs and products unchanged", async () => {
    const original = tab("a", "流程甲", ["s1"]);
    const { saved } = stubBackend(doc([original, tab("b", "流程乙", ["s2"])], "a"));
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-s1");
    await waitFor(() => expect(screen.getByTestId("wb-node-s1")).toHaveAttribute("data-status", "COMPLETED"));

    fireEvent.click(closeButton("流程甲"));
    // Gone from the strip, the canvas moves to the other graph …
    await screen.findByTestId("wb-node-s2");
    expect(screen.queryByRole("button", { name: "关闭 流程甲" })).toBeNull();
    // … but the document keeps it, marked, with everything it had.
    await waitFor(() => expect(saved().tabs.find((t) => t.tab_id === "a")?.closed_at).toBeTruthy());
    expect(saved().tabs.find((t) => t.tab_id === "a")).toMatchObject({ steps: original.steps, runs: original.runs });

    fireEvent.click(screen.getByTestId("wb-closed-graphs"));
    const row = await screen.findByTestId("wb-closed-row");
    expect(within(row).getByText("流程甲")).toBeInTheDocument();
    fireEvent.click(within(row).getByTestId("wb-reopen"));

    // Back on the canvas with its run state, and the document is as before.
    const node = await screen.findByTestId("wb-node-s1");
    await waitFor(() => expect(node).toHaveAttribute("data-status", "COMPLETED"));
    await waitFor(() => expect("closed_at" in saved().tabs.find((t) => t.tab_id === "a")!).toBe(false));
    expect(saved().tabs.find((t) => t.tab_id === "a")).toMatchObject(sameContent(original));
    expect(screen.queryByTestId("wb-closed-graphs")).toBeNull();
  });

  it("the undo offered right after closing goes through the same reopen", async () => {
    const original = tab("a", "流程甲", ["s1"]);
    const { saved } = stubBackend(doc([original, tab("b", "流程乙", ["s2"])], "a"));
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-s1");

    fireEvent.click(closeButton("流程甲"));
    await screen.findByTestId("wb-node-s2");
    const opts = (vi.mocked(toast).mock.calls as unknown as Array<[string, { action: { onClick: () => void } }]>).at(-1)![1];
    act(() => opts.action.onClick());

    await screen.findByTestId("wb-node-s1");
    await waitFor(() => expect("closed_at" in saved().tabs.find((t) => t.tab_id === "a")!).toBe(false));
    expect(saved().tabs.map((t) => t.tab_id)).toEqual(["a", "b"]); // not added a second time
    expect(saved().tabs.find((t) => t.tab_id === "a")).toMatchObject(sameContent(original));
  });
});

describe("a document with no open graph", () => {
  it("says so, and how to get a graph back, instead of an empty canvas", async () => {
    stubBackend(doc([
      tab("a", "流程甲", ["s1"], { closed_at: "2026-10-03T00:00:00Z" }),
      tab("b", "流程乙", ["s2"], { closed_at: "2026-10-03T00:01:00Z" }),
    ], "a"));
    render(<WorkbenchPanel threadId="t1" />);
    const notice = await screen.findByTestId("wb-no-open-graph");
    expect(notice).toHaveTextContent("当前没有打开的流程");
    expect(notice).toHaveTextContent("已关闭 2 个流程，可从「已关闭的流程」重新打开，也可新建一个流程。");
    expect(screen.queryByTestId("wb-canvas-empty")).toBeNull();

    fireEvent.click(within(notice).getByRole("button", { name: "查看已关闭的流程" }));
    const rows = await screen.findAllByTestId("wb-closed-row");
    expect(rows.map((r) => r.getAttribute("data-tab-id"))).toEqual(["b", "a"]); // newest closed first
  });

  it("a document that holds no tab at all is explained too", async () => {
    stubBackend(doc([], null));
    render(<WorkbenchPanel threadId="t1" />);
    expect(await screen.findByTestId("wb-no-open-graph")).toHaveTextContent("此会话的文档中没有可显示的流程");
  });

  it("one damaged tab record does not take the panel down", async () => {
    stubBackend(doc([
      tab("a", "流程甲", ["s1"]),
      { tab_id: "bad", panel: "bottom-up", steps: "oops", closed_at: "not-a-date" } as unknown as GraphTab,
    ], "a"));
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-s1");
    fireEvent.click(screen.getByTestId("wb-closed-graphs"));
    expect(await screen.findByTestId("wb-closed-row")).toHaveAttribute("data-tab-id", "bad");
  });
});

describe("a graph the agent creates", () => {
  it("leaves the user's view alone, shows a notice, and the notice switches on click", async () => {
    const { serve, saved } = stubBackend(doc([tab("a", "流程甲", ["s1"])], "a"));
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-s1");
    // Let the canvas's own first-sight layout write finish, so it cannot land on top of the agent's.
    await waitFor(() => expect(saved().tabs[0].positions).toHaveProperty("s1"));

    serve(doc([tab("a", "流程甲", ["s1"]), tab("g", "助手的流程", ["g1"], { origin: "agent" })], "a", { agent_tab_id: "g", updated_at: "u9" }));
    const notice = await screen.findByTestId("wb-agent-tab-notice", {}, { timeout: 4000 });
    expect(notice).toHaveTextContent("助手新建了流程「助手的流程」，当前视图未切换。");
    expect(screen.getByTestId("wb-node-s1")).toBeInTheDocument();
    expect(screen.queryByTestId("wb-node-g1")).toBeNull();

    fireEvent.click(screen.getByTestId("wb-agent-tab-switch"));
    await screen.findByTestId("wb-node-g1");
    expect(screen.queryByTestId("wb-agent-tab-notice")).toBeNull();
  }, 10000);
});

describe("SyncNotices", () => {
  it("says the content may be out of date when reads keep failing", () => {
    render(<SyncNotices statusStale={false} loadError={false} saveError={false} readStale onRetryLoad={() => {}} onRetrySave={() => {}} />);
    expect(screen.getByTestId("wb-read-stale")).toHaveTextContent("无法读取最新的流程内容，当前显示的可能不是最新状态。");
  });
});
