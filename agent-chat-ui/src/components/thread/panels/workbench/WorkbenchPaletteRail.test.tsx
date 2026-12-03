// The 工具 page of the workbench rail: family filter hints, entries that can
// be added from the keyboard, the floating summary card, collapsible groups
// with counts, and what shows while the registry loads or after it failed.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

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

vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    { steps }: { steps: { step_id: string; tool: string }[] },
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
      steps.map((s) => createElement("div", { key: s.step_id, "data-testid": `wb-node-${s.step_id}` }, s.tool)),
    );
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

function tool(name: string, family: string[], extra: Partial<RegistryTool> = {}): RegistryTool {
  return {
    name, label: `L:${name}`, summary: `about ${name}`, family, version: "1",
    origin: "builtin", available: true, unavailable_reason: null,
    multi_parent: "single", inputs: [], outputs: [], ...extra,
  };
}

const TOOLS = [
  tool("abacus", ["bottom-up", "report"]),
  tool("topfd", ["top-down", "deconvolution"]),
  tool("flashdeconv", ["top-down", "deconvolution"]),
  tool("toppic", ["top-down", "search-engine"]),
];

type ToolsAnswer = { tools: RegistryTool[] } | { status: number } | "hang";

/** GET /api/tools answers from `answers` in turn (the last one repeats). */
function stubBackend(answers: ToolsAnswer[] = [{ tools: TOOLS }]) {
  let stored: GraphDocV3 = {
    schema_version: 3, active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [{
      tab_id: "t1", panel: "bottom-up", title: "Untitled-1", origin: "user", steps: [], edges: [],
      positions: {}, runs: [], selection: [], raw_paths: [],
    } as GraphTab],
    updated_at: "u0",
  };
  let rev = 0;
  let call = 0;
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools\/([^?]+)/.test(url)) return { ok: false, status: 404, json: async () => ({}) } as Response;
    if (/\/api\/tools(\?|$)/.test(url)) {
      const a = answers[Math.min(call++, answers.length - 1)];
      if (a === "hang") return new Promise<Response>(() => {});
      if ("status" in a) return { ok: false, status: a.status, json: async () => ({}) } as Response;
      return ok({ rev: "r1", tools: a.tools, invalid: [] });
    }
    if (url.includes("/graph-docs")) {
      if (init?.method === "PUT") {
        stored = { ...(JSON.parse(String(init.body)).doc as GraphDocV3), updated_at: `u${++rev}` };
        return ok({ ok: true, updated_at: stored.updated_at });
      }
      return ok({ doc: stored });
    }
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  }));
  return { saved: () => stored };
}

/** An entry by tool id (its label also shows in the summary card). */
const item = (name: string) =>
  document.querySelector<HTMLElement>(`.bu-palette__item[data-tool-id="${name}"]`)!;

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
  vi.useRealTimers();
  window.localStorage.clear();
});

describe("workbench tool rail", () => {
  it("restores collapsed families after an empty search, by clearing the input or using the clear action", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:topfd");
    const family = () => screen.getByRole("button", { name: "反卷积，2 个工具" });
    fireEvent.click(family());
    expect(family()).toHaveAttribute("aria-expanded", "false");
    expect(item("topfd")).toBeNull();
    for (const clear of ["input", "button"]) {
      fireEvent.change(screen.getByTestId("wb-tool-search"), { target: { value: "no-such-tool-20261025" } });
      expect(screen.getByText("没有匹配的工具")).toBeVisible();
      expect(item("topfd")).toBeNull();
      if (clear === "input") {
        fireEvent.change(screen.getByTestId("wb-tool-search"), { target: { value: "" } });
      } else {
        fireEvent.click(screen.getByRole("button", { name: "清除搜索" }));
      }
      expect(family()).toHaveAttribute("aria-expanded", "false");
      expect(item("topfd")).toBeNull();
      expect(item("toppic")).not.toBeNull();
    }
    fireEvent.click(family());
    expect(item("topfd")).not.toBeNull();
  });

  it("provides a keyboard reachable close action while the workbench is full screen", async () => {
    stubBackend();
    const close = vi.fn();
    render(<WorkbenchPanel threadId="t1" onClose={close} />);
    await screen.findByText("L:topfd");
    fireEvent.click(screen.getByTestId("wb-fullscreen"));
    const button = screen.getByTestId("wb-close");
    button.focus();
    expect(button).toHaveFocus();
    fireEvent.click(button);
    expect(close).toHaveBeenCalledOnce();
  });

  it("explains each family filter in its title, Top-down / Bottom-up in plain words", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:topfd");
    const filter = screen.getByRole("group", { name: "族筛选" });
    const titles = within(filter).getAllByRole("button").map((b) => b.getAttribute("title"));
    expect(titles[1]).toContain("自上而下（完整蛋白质）");
    expect(titles[2]).toContain("自下而上（肽段）");
    expect(titles.every(Boolean)).toBe(true);
  });

  it("orders groups the way a workflow runs, not the registry's order", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:topfd");
    expect(
      [...document.querySelectorAll(".bu-palette__group-name")].map((el) => el.textContent),
    ).toEqual(["反卷积", "搜库引擎", "报告"]);
  });

  it("adds a tool with Enter or Space on its focused entry", async () => {
    const { saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:topfd");

    const topfd = item("topfd");
    expect(topfd).toHaveAttribute("tabindex", "0");
    expect(topfd).toHaveAttribute("role", "button");
    fireEvent.keyDown(topfd, { key: "Enter" });
    expect(await screen.findByTestId("wb-node-topfd")).toBeInTheDocument();
    fireEvent.keyDown(item("toppic"), { key: " " });
    expect(await screen.findByTestId("wb-node-toppic")).toBeInTheDocument();
    await waitFor(() =>
      expect(saved().tabs[0].steps.map((s) => s.tool)).toEqual(["topfd", "toppic"]),
    );
  });

  it("shows the summary card on hover after a delay and on focus at once", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:topfd");

    vi.useFakeTimers();
    fireEvent.mouseEnter(item("topfd"));
    expect(screen.queryByRole("tooltip")).toBeNull();
    act(() => vi.advanceTimersByTime(400));
    const tip = screen.getByRole("tooltip");
    expect(tip).toHaveTextContent("about topfd");
    expect(tip).toHaveTextContent("双击、按 Enter 添加");
    // The card is not inside the entry: the entry's text stays the tool name.
    expect(item("topfd")).toHaveTextContent(/^L:topfd$/);
    expect(item("topfd")).toHaveAttribute("aria-describedby", tip.id);
    fireEvent.mouseLeave(item("topfd"));
    expect(screen.queryByRole("tooltip")).toBeNull();
    vi.useRealTimers();

    act(() => item("toppic").focus());
    expect(screen.getByRole("tooltip")).toHaveTextContent("about toppic");
  });

  it("counts each group, collapses it, and walks entries with the arrow keys", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:topfd");

    const head = screen.getByRole("button", { name: "反卷积，2 个工具" });
    expect(head).toHaveAttribute("aria-expanded", "true");
    expect(head).toHaveTextContent("2");

    act(() => head.focus());
    fireEvent.keyDown(head, { key: "ArrowDown" });
    expect(document.activeElement).toBe(item("topfd"));
    fireEvent.keyDown(document.activeElement!, { key: "ArrowDown" });
    expect(document.activeElement).toBe(item("flashdeconv"));

    fireEvent.click(head);
    expect(head).toHaveAttribute("aria-expanded", "false");
    expect(item("topfd")).toBeNull();
    expect(item("toppic")).not.toBeNull();
  });

  it("shows a skeleton while the registry loads", async () => {
    stubBackend(["hang"]);
    render(<WorkbenchPanel threadId="t1" />);
    expect(await screen.findByRole("status", { name: "正在加载工具…" })).toBeInTheDocument();
    expect(document.querySelector(".bu-palette__item")).toBeNull();
  });

  it("says why the registry failed and retries it", async () => {
    stubBackend([{ status: 500 }, { tools: TOOLS }]);
    render(<WorkbenchPanel threadId="t1" />);
    const alert = await screen.findByTestId("wb-tools-error");
    expect(alert).toHaveTextContent("工具列表加载失败");
    expect(alert).toHaveTextContent("GET /api/tools → 500");
    fireEvent.click(within(alert).getByRole("button", { name: "重试" }));
    expect(await screen.findByText("L:topfd")).toBeInTheDocument();
    expect(screen.queryByTestId("wb-tools-error")).toBeNull();
  });

  it("says the backend service is not ready on a 503, not that there are no tools", async () => {
    stubBackend([{ status: 503 }]);
    render(<WorkbenchPanel threadId="t1" />);
    const alert = await screen.findByTestId("wb-tools-error");
    expect(alert).toHaveTextContent("后端服务未就绪");
    expect(alert).not.toHaveTextContent("工具列表加载失败");
    expect(screen.queryByText(/暂无可用工具/)).toBeNull();
  });

  it("tells an empty family from a search that matched nothing, and clears the search", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:topfd");

    fireEvent.click(screen.getByRole("button", { name: "分析" }));
    expect(screen.getByText("此类别下暂无工具")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "全部" }));
    fireEvent.change(screen.getByTestId("wb-tool-search"), { target: { value: "zzz" } });
    expect(screen.getByText("没有匹配的工具")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "清除搜索" }));
    expect(screen.getByTestId("wb-tool-search")).toHaveValue("");
    expect(screen.getByText("L:topfd")).toBeInTheDocument();
  });
});
