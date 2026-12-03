import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";

import { RunsSection } from "./RunsSection";

const RUNS = [
  {
    node_id: "n-new", status: "COMPLETED",
    submitted_at: "2026-09-02T08:30:00Z", finished_at: "2026-09-02T08:41:00Z",
    duration_seconds: 660, output_files: ["/out/new.msalign"],
    params: { max_charge: 30 },
    facts: { proteoforms: { count: 7 } },
  },
  {
    node_id: "n-old", status: "FAILED",
    submitted_at: "2026-09-01T08:30:00Z", finished_at: null,
    duration_seconds: null, output_files: [],
    params: { max_charge: 20 },
  },
];

function stubRuns(runs: unknown[] = RUNS) {
  const fetchMock = vi.fn(
    async (_url: RequestInfo | URL) =>
      ({ ok: true, json: async () => ({ runs }) }) as Response,
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

type Overrides = {
  panel: "bottom-up" | "top-down";
  pinnedNodeId: string | null;
};

function renderSection(overrides: Partial<Overrides> = {}) {
  const onPin = vi.fn();
  render(
    <RunsSection
      threadId="t1"
      tabId="tab-1"
      panel="bottom-up"
      stepId="B"
      pinnedNodeId={null}
      onPin={onPin}
      {...overrides}
    />,
  );
  return { onPin };
}

beforeEach(() => {
  // Unstub before mounting, never in afterEach: cleanup runs last and an
  // unmount then flushes into the real fetch.
  vi.unstubAllGlobals();
});

describe("RunsSection", () => {
  it("asks for that step's history on its own panel", async () => {
    const fetchMock = stubRuns();
    renderSection({ panel: "top-down" });

    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    expect(String(fetchMock.mock.calls[0][0])).toBe(
      "/api/dag-tab-runs/steps/B?thread_id=t1&tab_id=tab-1&panel=top-down&shards=all&limit=50",
    );
  });

  it("lists every attempt newest first, with its status, duration and facts", async () => {
    stubRuns();
    renderSection();

    const newest = await screen.findByTestId("run-row-n-new");
    expect(newest).toHaveTextContent("已完成");
    // Beijing time, not the UTC the backend stores.
    expect(newest).toHaveTextContent("09-02 16:30:00");
    expect(newest).toHaveTextContent("11 分");
    expect(newest).toHaveTextContent("蛋白型数 7");

    // A failed attempt stays listed — comparing attempts is the point.
    const oldest = screen.getByTestId("run-row-n-old");
    expect(oldest).toHaveTextContent("失败");

    const rows = screen.getAllByTestId(/^run-row-/);
    expect(rows.map((r) => r.getAttribute("data-testid"))).toEqual([
      "run-row-n-new", "run-row-n-old",
    ]);
  });

  it("hands the whole run up when one is pinned, so its products can be reused", async () => {
    stubRuns();
    const { onPin } = renderSection();

    await screen.findByTestId("run-row-n-new");
    fireEvent.click(screen.getByTestId("run-pin-n-new"));

    expect(onPin).toHaveBeenCalledWith(
      expect.objectContaining({
        node_id: "n-new",
        output_files: ["/out/new.msalign"],
      }),
    );
  });

  it("marks the pinned run and unpins it on a second click", async () => {
    stubRuns();
    const { onPin } = renderSection({ pinnedNodeId: "n-new" });

    const pinned = await screen.findByTestId("run-row-n-new");
    expect(pinned).toHaveAttribute("data-pinned", "true");
    expect(screen.getByTestId("run-row-n-old")).toHaveAttribute("data-pinned", "false");

    fireEvent.click(screen.getByTestId("run-pin-n-new"));
    expect(onPin).toHaveBeenCalledWith(null);
  });

  it("says so when the step has never run", async () => {
    stubRuns([]);
    renderSection();

    expect(await screen.findByTestId("runs-empty")).toBeInTheDocument();
  });

  it("renders nothing, and asks the backend nothing, without a step", async () => {
    const fetchMock = stubRuns();
    const { container } = render(
      <RunsSection
        threadId="t1" tabId="tab-1" panel="bottom-up"
        stepId={null} pinnedNodeId={null} onPin={vi.fn()}
      />,
    );

    expect(container).toBeEmptyDOMElement();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("shows a failure when the request fails", async () => {
    const fetchMock = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });
    vi.stubGlobal("fetch", fetchMock);
    render(
      <RunsSection
        threadId="t1" tabId="tab-1" panel="bottom-up"
        stepId="B" pinnedNodeId={null} onPin={vi.fn()}
      />,
    );

    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    expect(await screen.findByRole("alert")).toHaveTextContent("运行历史加载失败，显示的内容可能不是最新");
  });
});

const props = { threadId: "t1", tabId: "tab-1", panel: "bottom-up" as const,
  stepId: "B", pinnedNodeId: null, onPin: vi.fn() };
function deferred() {
  let resolve!: (value: Response) => void;
  const promise = new Promise<Response>((r) => { resolve = r; });
  return { promise, resolve };
}
function page(id: string, next_cursor: string | null = null) {
  return { ok: true, json: async () => ({ runs: [{ ...RUNS[0], node_id: id }], total: 2, next_cursor }) } as Response;
}
it("requests one page for 200 shards", async () => {
  const fetchMock = stubRuns([]);
  render(<RunsSection {...props} stepKeys={Array.from({ length: 200 }, (_, i) => `B[${i}]`)} />);
  await screen.findByTestId("runs-empty");
  expect(fetchMock).toHaveBeenCalledTimes(1);
});
it("keeps old data with a visible warning when refresh fails", async () => {
  const fetchMock = stubRuns();
  const view = render(<RunsSection {...props} refreshKey="1" />);
  await screen.findByTestId("run-row-n-new");
  fetchMock.mockRejectedValue(new Error("offline"));
  view.rerender(<RunsSection {...props} refreshKey="2" />);
  expect(await screen.findByRole("alert")).toHaveTextContent("运行历史加载失败，显示的内容可能不是最新");
  expect(screen.getByTestId("run-row-n-new")).toBeInTheDocument();
});
it.each(["stepId", "threadId", "tabId", "panel", "refreshKey"])("discards late results after %s changes", async (key) => {
  const old = deferred();
  const fetchMock = vi.fn().mockReturnValueOnce(old.promise).mockResolvedValue(page("current"));
  vi.stubGlobal("fetch", fetchMock);
  const view = render(<RunsSection {...props} refreshKey="1" />);
  view.rerender(<RunsSection {...props} refreshKey="1" {...{ [key]: key === "panel" ? "top-down" : "other" }} />);
  await screen.findByTestId("run-row-current");
  await act(async () => { old.resolve(page("stale")); });
  expect(screen.queryByTestId("run-row-stale")).not.toBeInTheDocument();
  expect(screen.getByTestId("run-row-current")).toBeInTheDocument();
});
it("loads the next page and rejects its response after refresh", async () => {
  const old = deferred();
  const fetchMock = vi.fn().mockResolvedValueOnce(page("first", "cursor+/=50"))
    .mockReturnValueOnce(old.promise).mockResolvedValueOnce(page("fresh"));
  vi.stubGlobal("fetch", fetchMock);
  const view = render(<RunsSection {...props} refreshKey="1" />);
  fireEvent.click(await screen.findByRole("button", { name: "加载更多" }));
  expect(String(fetchMock.mock.calls[1][0])).toContain("cursor=cursor%2B%2F%3D50");
  view.rerender(<RunsSection {...props} refreshKey="2" />);
  await screen.findByTestId("run-row-fresh");
  await act(async () => { old.resolve(page("stale-page")); });
  expect(screen.queryByTestId("run-row-stale-page")).not.toBeInTheDocument();
});
it("times out the entire request including response body after ten seconds", async () => {
  vi.useFakeTimers();
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: () => new Promise(() => {}) });
  vi.stubGlobal("fetch", fetchMock);
  try {
    render(<RunsSection {...props} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(10000); });
    expect(screen.getByRole("alert")).toHaveTextContent("运行历史加载失败，显示的内容可能不是最新");
    expect(fetchMock.mock.calls[0][1].signal.aborted).toBe(true);
  } finally { vi.useRealTimers(); }
});

it("appends a successful second page", async () => {
  const fetchMock = vi.fn().mockResolvedValueOnce(page("first", "cursor+/=50")).mockResolvedValueOnce(page("second"));
  vi.stubGlobal("fetch", fetchMock);
  render(<RunsSection {...props} />);
  fireEvent.click(await screen.findByRole("button", { name: "加载更多" }));
  await screen.findByTestId("run-row-second");
  expect(screen.getByTestId("run-row-first")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "加载更多" })).not.toBeInTheDocument();
});
it("shows HTTP failures rather than empty history", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false, status: 500 }));
  render(<RunsSection {...props} />);
  expect(await screen.findByRole("alert")).toHaveTextContent("运行历史加载失败，显示的内容可能不是最新");
});

it("can retry a failed next page without duplicating the first", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(page("first", "cursor+/=50"))
    .mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce(page("second")));
  render(<RunsSection {...props} />);
  fireEvent.click(await screen.findByRole("button", { name: "加载更多" }));
  await screen.findByRole("alert");
  fireEvent.click(screen.getByRole("button", { name: "加载更多" }));
  await screen.findByTestId("run-row-second");
  expect(screen.getAllByTestId("run-row-first")).toHaveLength(1);
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

it.each([
  ["zh", "加载更多", "运行历史加载失败，显示的内容可能不是最新"],
  ["en", "Load more", "Run history could not be loaded. The displayed content may not be up to date."],
])("localizes history pagination and failure in %s", async (lang, loadMore, failure) => {
  window.localStorage.setItem(LANG_STORAGE_KEY, lang);
  vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(page("first", "next"))
    .mockRejectedValueOnce(new Error("offline")));
  try {
    render(<LangProvider><RunsSection {...props} /></LangProvider>);
    fireEvent.click(await screen.findByRole("button", { name: loadMore }));
    expect(await screen.findByRole("alert")).toHaveTextContent(failure);
    expect(screen.getByTestId("run-row-first")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: loadMore })).toBeEnabled();
  } finally {
    window.localStorage.removeItem(LANG_STORAGE_KEY);
  }
});
