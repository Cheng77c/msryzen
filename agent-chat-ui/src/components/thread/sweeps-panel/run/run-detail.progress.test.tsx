import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { LangProvider } from "@/i18n";
import type { SweepStatus } from "@/lib/sweep-types";
import { SweepListView } from "../sweep-list-view";
import { RunDetail } from "./run-detail";
import { cycles, jointStatus, trialsView } from "./fixtures.test";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const now = Date.parse("2026-11-13T12:07:00Z");
const sampleLog = "2026-11-13 12:06:45 INFO toppic | One unexpected shift filtering - processing 40.1%.";
const initialStatus = {
  ...jointStatus({
    run_id: "autosearch-f8af2c4bc0", state: "RUNNING", created_at: "2026-11-13T11:59:50Z",
    started_at: "2026-11-13T12:00:00Z", cycles_total: 0, cycles_completed: 0,
    latest_cycle_id: null, latest_cycle_status: null, baseline_id: null, baseline_pfm: null,
    best_proteoform_pass_count: null, scheduler: null, mode: null, validation: null,
    goal: null, budget: null, engine: null, cpu_hours_used: null,
  }),
  queued: false,
  heartbeat_at: "2026-11-13T12:06:45Z",
  stage_diagnostics: { recent: [{ stage: "topfd", tool: "topfd", status: "exited" }] },
};

type FixtureStatus = SweepStatus & {
  queued?: boolean;
  heartbeat_at?: string | null;
  stage_diagnostics?: { recent: { stage?: string; tool?: string; status?: string }[] } | null;
};

type Options = {
  status?: FixtureStatus;
  log?: string | null;
  logFails?: boolean;
  rounds?: ReturnType<typeof cycles>;
  ledger?: ReturnType<typeof trialsView>;
};

function mockApi(options: Options = {}) {
  const status = options.status ?? initialStatus;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/autosearch" || url.startsWith("/api/autosearch?")) {
      return Response.json({ runs: [{
        run_id: status.run_id, state: status.state, created_at: status.created_at,
        started_at: status.started_at, finished_at: status.finished_at,
      }] });
    }
    if (url.includes("/log?")) {
      if (options.logFails) return new Response("error", { status: 503 });
      return Response.json({ text: options.log === undefined ? sampleLog : options.log ?? "" });
    }
    if (url.endsWith("/cycles")) return Response.json({ cycles: options.rounds ?? [] });
    if (url.endsWith("/trials")) return Response.json(options.ledger ?? { trials: [], effects: [], evidence: {}, selection_split: "A" });
    if (url.endsWith("/hypotheses")) return Response.json({ hypotheses: [] });
    if (url.endsWith("/scratch")) return Response.json({ entries: [] });
    if (url.endsWith("/steering")) return Response.json({ directives: [] });
    if (url.endsWith("/results") || url.endsWith("/candidate-modifications")) return Response.json(null);
    if (url === `/api/autosearch/${status.run_id}`) return Response.json(status);
    throw new Error(`Unexpected request: ${url}`);
  }));
}

function showDetail() {
  return render(<NuqsTestingAdapter searchParams="?threadId=t1"><LangProvider><RunDetail runId="autosearch-f8af2c4bc0" onBack={() => {}} onClose={() => {}} /></LangProvider></NuqsTestingAdapter>);
}

beforeEach(() => {
  vi.spyOn(Date, "now").mockReturnValue(now);
  globalThis.ResizeObserver ??= class { observe() {} unobserve() {} disconnect() {} } as unknown as typeof ResizeObserver;
  Element.prototype.scrollIntoView ??= () => {};
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("AutoSearch live progress", () => {
  it("P1: renders the baseline, tool, step, percent, elapsed time and expandable recent log", async () => {
    mockApi();
    showDetail();
    const progress = await screen.findByTestId("current-progress");
    await waitFor(() => expect(progress).toHaveTextContent("40.1%"));
    expect(progress).toHaveTextContent("基线搜索");
    expect(progress).toHaveTextContent("toppic");
    expect(progress).toHaveTextContent("One unexpected shift filtering");
    expect(progress).toHaveTextContent("toppic · One unexpected shift filtering · 40.1%");
    expect(progress).toHaveTextContent("已运行 7 分钟");
    expect(progress).toHaveTextContent("最近一次心跳 15 秒前");
    expect(progress).not.toHaveTextContent("可能已停滞");
    fireEvent.click(within(progress).getByRole("button", { name: /运行日志/ }));
    expect(within(progress).getByText(sampleLog)).toBeInTheDocument();
    const walker = document.createTreeWalker(screen.getByTestId("run-detail"), NodeFilter.SHOW_TEXT);
    const visibleText: string[] = [];
    while (walker.nextNode()) {
      const text = walker.currentNode.textContent?.trim();
      if (text) visibleText.push(text);
    }
    console.info(`RENDERED_PAGE_SNAPSHOT_BEGIN\n${visibleText.join("\n")}\nRENDERED_PAGE_SNAPSHOT_END`);
  });

  it.each([
    ["no percentage", { log: "runner is still active", status: initialStatus }],
    ["no diagnostics", { log: sampleLog, status: { ...initialStatus, stage_diagnostics: undefined } }],
    ["log request failed", { logFails: true, status: initialStatus }],
  ])("P2: remains informative with %s", async (_name, options) => {
    mockApi(options);
    showDetail();
    const progress = await screen.findByTestId("current-progress");
    expect(progress).toHaveTextContent("正在运行");
    expect(progress).toHaveTextContent("最近一次心跳 15 秒前");
    if ("log" in options && options.log === "runner is still active") await waitFor(() => expect(progress).toHaveTextContent("runner is still active"));
    if ("log" in options && options.log === sampleLog) await waitFor(() => expect(progress).toHaveTextContent("40.1%"));
    if ("logFails" in options) {
      fireEvent.click(within(progress).getByRole("button", { name: /运行日志/ }));
      expect(await within(progress).findByText("暂时无法获取运行日志")).toBeInTheDocument();
    }
  });

  it.each([
    ["2026-11-13T12:06:15Z", false],
    ["2026-11-13T12:06:14Z", true],
  ])("P3: uses the backend 45 second heartbeat threshold (%s)", async (heartbeat, stale) => {
    mockApi({ status: { ...initialStatus, heartbeat_at: heartbeat } });
    showDetail();
    const progress = await screen.findByTestId("current-progress");
    expect(progress.textContent?.includes("长时间无更新，可能已停滞")).toBe(stale);
  });

  it("P3: heartbeat age advances even without another response", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    mockApi({ status: { ...initialStatus, heartbeat_at: "2026-11-13T12:06:30Z" } });
    showDetail();
    const progress = await screen.findByTestId("current-progress");
    await waitFor(() => expect(progress).toHaveTextContent("40.1%"));
    expect(progress).toHaveTextContent("最近一次心跳 30 秒前");
    vi.mocked(Date.now).mockReturnValue(now + 16_000);
    act(() => { vi.advanceTimersByTime(5_000); });
    expect(progress).toHaveTextContent("最近一次心跳 46 秒前");
    expect(progress).toHaveTextContent("长时间无更新，可能已停滞");
  });

  it.each([
    ["zh", "排队中", "同一时间只运行一个 AutoSearch，将在前面的任务结束后自动开始"],
    ["en", "Queued", "Only one AutoSearch runs at a time. This run will start automatically after earlier runs finish."],
  ])("P4: describes the queue in detail and list in %s", async (lang, label, explanation) => {
    localStorage.setItem("td.lang", lang);
    const status: FixtureStatus = { ...initialStatus, state: "CREATED", queued: true, started_at: null, heartbeat_at: null };
    mockApi({ status });
    const detail = showDetail();
    expect(await screen.findByText(explanation)).toBeInTheDocument();
    expect(screen.getByTestId("run-state")).toHaveTextContent(label);
    detail.unmount();
    const list = render(<LangProvider><SweepListView onOpenDetail={() => {}} onStartClick={() => {}} /></LangProvider>);
    expect(await screen.findByText(explanation)).toBeInTheDocument();
    expect(screen.getByText(label)).toBeInTheDocument();
    list.unmount();
    mockApi({ status: { ...status, queued: false } });
    const created = showDetail();
    expect(await screen.findByTestId("run-state")).not.toHaveTextContent(label);
    expect(screen.queryByText(explanation)).not.toBeInTheDocument();
    created.unmount();
  });

  it("P4: keeps the run list visible while a queue status request is pending", async () => {
    const status: FixtureStatus = { ...initialStatus, state: "CREATED", queued: true, started_at: null };
    mockApi({ status });
    const respondingFetch = globalThis.fetch;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) =>
      String(input) === `/api/autosearch/${status.run_id}`
        ? new Promise<Response>(() => {})
        : respondingFetch(input),
    ));
    render(<LangProvider><SweepListView onOpenDetail={() => {}} onStartClick={() => {}} /></LangProvider>);
    expect(await screen.findByText(status.run_id)).toBeInTheDocument();
  });

  it("P5: keeps existing rounds and shows the active round above them", async () => {
    const status: FixtureStatus = { ...initialStatus, cycles_total: 4, cycles_completed: 3, latest_cycle_id: 4, heartbeat_at: "2026-11-13T12:06:14Z" };
    mockApi({ status, rounds: cycles(4), ledger: trialsView() });
    const detail = showDetail();
    expect(await screen.findByTestId("round-1")).toBeInTheDocument();
    expect(screen.getByTestId("round-4")).toHaveTextContent("进行中");
    const compact = screen.getByTestId("active-progress");
    await waitFor(() => expect(compact).toHaveTextContent("40.1%"));
    expect(compact).toHaveTextContent("正在进行：第 4 轮");
    expect(compact).toHaveTextContent("长时间无更新，可能已停滞");
    expect(screen.queryByTestId("current-progress")).not.toBeInTheDocument();
    detail.unmount();
    for (const state of ["COMPLETED", "ABORTED", "INTERRUPTED"] as const) {
      mockApi({ status: { ...initialStatus, state, finished_at: "2026-11-13T12:06:00Z" } });
      const finished = showDetail();
      await screen.findByTestId("run-state");
      expect(screen.queryByTestId("current-progress")).not.toBeInTheDocument();
      expect(screen.queryByTestId("active-progress")).not.toBeInTheDocument();
      finished.unmount();
    }
  });

  it("P2: reports unavailable heartbeat without a false stalled warning", async () => {
    mockApi({ status: { ...initialStatus, heartbeat_at: null, stage_diagnostics: null }, log: "still active" });
    showDetail();
    const progress = await screen.findByTestId("current-progress");
    expect(progress).toHaveTextContent("暂无心跳信息");
    expect(progress).not.toHaveTextContent("可能已停滞");
  });

  it("P1: keeps internal paths and function calls out of the displayed log", async () => {
    mockApi({ log: [
      String.raw`Read \\host\share\input.mzML`,
      String.raw`Copy results\input.mzML`,
      String.raw`    at secret_worker (C:\private\agent.js:10:2)`,
      "File \"/private/work/service.py\", line 42, in secret_step",
      "starting /private/work/input.mzML via module.internal_call()",
    ].join("\n") });
    showDetail();
    const progress = await screen.findByTestId("current-progress");
    await waitFor(() => expect(progress).toHaveTextContent("starting"));
    fireEvent.click(within(progress).getByRole("button", { name: /运行日志/ }));
    expect(progress).not.toHaveTextContent("/private/work/input.mzML");
    expect(progress).not.toHaveTextContent("internal_call");
    expect(progress).not.toHaveTextContent("secret_step");
    expect(progress).not.toHaveTextContent("host\\share");
    expect(progress).not.toHaveTextContent("results\\input.mzML");
    expect(progress).not.toHaveTextContent("secret_worker");
  });

});
