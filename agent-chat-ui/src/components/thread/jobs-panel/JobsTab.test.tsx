import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import type { FocusEntry, FocusJob } from "@/lib/thread-activity";
import type { DockTabProps } from "../shell/dock-types";
import { useWorkspaceDock } from "../shell/useWorkspaceDock";
import { JobsTab } from "./JobsTab";

const activityMock = vi.hoisted(() => ({
  focus: null as FocusEntry | null,
  clockOffsetMs: 0,
  refreshFocus: vi.fn(async () => {}),
}));

const toastMock = vi.hoisted(() => ({
  success: vi.fn(),
  error: vi.fn(),
}));

vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({
    rowStateOf: () => "idle",
    unreadOf: () => false,
    notify: { system: false, showTitle: true },
    setNotify: async () => {},
    focus: activityMock.focus,
    jobsSignal: 0,
    goalSignal: 0,
    clockOffsetMs: activityMock.clockOffsetMs,
    refreshFocus: activityMock.refreshFocus,
  }),
}));

vi.mock("sonner", () => ({ toast: toastMock }));

function renderJobsTab(jobs: FocusJob[], over: Partial<DockTabProps> = {}) {
  activityMock.focus = {
    thread_id: "t-jobs",
    state: "waiting_background",
    segment: null,
    active_run: null,
    jobs,
    wake: { pending: false },
  };
  const props: DockTabProps = {
    threadId: "t-jobs",
    workspace: "/ws",
    active: true,
    params: {},
    setParams: vi.fn(),
    requestFocus: vi.fn(),
    insertIntoComposer: vi.fn(),
    closeDock: vi.fn(),
    ...over,
  };
  return render(
    <LangProvider>
      <JobsTab {...props} />
    </LangProvider>,
  );
}

beforeEach(() => {
  window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
  activityMock.clockOffsetMs = 0;
  activityMock.refreshFocus.mockClear();
  toastMock.success.mockClear();
  toastMock.error.mockClear();
  HTMLElement.prototype.scrollIntoView = vi.fn();
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  window.localStorage.clear();
});

describe("JobsTab (§9.1)", () => {
  it("作业列表为空时不展示作业行并给出书面空状态，不发网络请求", () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    renderJobsTab([]);
    expect(screen.getByText("当前对话暂无后台作业。")).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("显示作业名称、种类、状态与错误码及唤醒标识，运行时长按服务端时钟偏差校正", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: false });
    const baseMs = Date.parse("2026-11-25T10:00:00.000Z");
    vi.setSystemTime(baseMs);
    // Server clock is 30s ahead of client clock; job started at 10:00:25Z (5s ago on server).
    activityMock.clockOffsetMs = 30_000;
    const jobs: FocusJob[] = [
      {
        id: "wf-1",
        kind: "workflow",
        label: "TopPIC search",
        state: "RUNNING",
        started_at: "2026-11-25T10:00:25.000Z",
        will_wake: true,
      },
      {
        id: "conv-1",
        kind: "conversion",
        label: "RAW convert",
        state: "FAILED",
        error_code: "TOOL_EXIT_2",
        started_at: "2026-11-25T09:50:00.000Z",
        ended_at: "2026-11-25T09:51:05.000Z",
        will_wake: false,
      },
    ];

    renderJobsTab(jobs);
    expect(screen.getByText("TopPIC search")).toBeInTheDocument();
    expect(screen.getByText("工作流")).toBeInTheDocument();
    expect(screen.getByText("运行中")).toBeInTheDocument();
    expect(screen.getByText("完成后唤醒")).toBeInTheDocument();
    expect(screen.getByText("已运行 00:00:05")).toBeInTheDocument();

    expect(screen.getByText("RAW convert")).toBeInTheDocument();
    expect(screen.getByText(/失败/)).toBeInTheDocument();
    expect(screen.getByText(/TOOL_EXIT_2/)).toBeInTheDocument();
    expect(screen.getByText("已运行 00:01:05")).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    expect(screen.getByText("已运行 00:00:07")).toBeInTheDocument();
    // Terminal job clock stays frozen.
    expect(screen.getByText("已运行 00:01:05")).toBeInTheDocument();
  });

  it("日志抽屉按游标每 2 秒轮询，页面隐藏时暂停，done 后永久停止轮询", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: false });
    let hidden = false;
    vi.spyOn(document, "hidden", "get").mockImplementation(() => hidden);

    const calls: string[] = [];
    const responses = [
      {
        lines: ["first line"],
        offset: 11,
        start: 0,
        done: false,
        status: "RUNNING",
        file_token: "tok-a",
      },
      {
        lines: ["second line"],
        offset: 23,
        start: 11,
        done: false,
        status: "RUNNING",
        file_token: "tok-a",
      },
      {
        lines: ["final line"],
        offset: 34,
        start: 23,
        done: true,
        status: "COMPLETED",
        file_token: "tok-a",
      },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        calls.push(String(input));
        const body = responses.shift() ?? { lines: [], offset: 34, done: true };
        return new Response(JSON.stringify(body), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }),
    );

    renderJobsTab([
      { id: "job-log-1", kind: "bash", label: "Run script", state: "RUNNING", will_wake: true },
    ]);
    // Log is not polled until the log viewer is opened.
    expect(calls).toHaveLength(0);

    fireEvent.click(screen.getByTestId("job-log-job-log-1"));
    await act(async () => {});
    expect(calls).toHaveLength(1);
    expect(calls[0]).toContain("/api/job-log?id=job-log-1&offset=0");
    expect(calls[0]).toContain("thread_id=t-jobs");
    expect(screen.getByText("first line")).toBeInTheDocument();

    // 2s visible poll sends incremented offset and file_token.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    expect(calls).toHaveLength(2);
    expect(calls[1]).toContain("offset=11");
    expect(calls[1]).toContain("file_token=tok-a");
    expect(screen.getByText("second line")).toBeInTheDocument();

    // Hidden page pauses polling completely.
    hidden = true;
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
      await vi.advanceTimersByTimeAsync(6000);
    });
    expect(calls).toHaveLength(2);

    // Restoring visibility triggers next poll returning done: true, which permanently stops polling.
    hidden = false;
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    expect(calls).toHaveLength(3);
    expect(screen.getByText("final line")).toBeInTheDocument();
    expect(screen.getByText("作业已结束")).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000);
    });
    expect(calls).toHaveLength(3);
  });

  it("取消按钮仅对可取消状态启用，且二次确认后才发 POST /jobs/{id}/cancel", async () => {
    const fetchMock = vi.fn(async (_input: RequestInfo | URL, _init?: RequestInit) =>
      new Response(JSON.stringify({ run_id: "j-run", kind: "workflow", state: "CANCEL_REQUESTED" }), {
        status: 202,
        headers: { "content-type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    renderJobsTab([
      { id: "j-run", kind: "workflow", label: "Active wf", state: "RUNNING" },
      { id: "j-queued", kind: "conversion", label: "Queued conv", state: "QUEUED" },
      { id: "j-dec", kind: "autosearch", label: "Need dec", state: "NEEDS_DECISION" },
      { id: "j-int", kind: "bash", label: "Interrupted bash", state: "INTERRUPTED" },
      { id: "j-done", kind: "workflow", label: "Done wf", state: "COMPLETED" },
      { id: "j-creq", kind: "workflow", label: "Cancelling wf", state: "CANCEL_REQUESTED" },
    ]);

    expect(screen.getByTestId("job-cancel-j-run")).toBeEnabled();
    expect(screen.getByTestId("job-cancel-j-queued")).toBeEnabled();
    expect(screen.getByTestId("job-cancel-j-dec")).toBeEnabled();
    expect(screen.getByTestId("job-cancel-j-int")).toBeEnabled();
    expect(screen.queryByTestId("job-cancel-j-done")).toBeNull();
    expect(screen.queryByTestId("job-cancel-j-creq")).toBeNull();

    // First click opens double confirmation without calling API.
    fireEvent.click(screen.getByTestId("job-cancel-j-run"));
    expect(fetchMock).not.toHaveBeenCalled();

    fireEvent.click(screen.getByTestId("job-cancel-confirm-j-run"));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    expect(String(fetchMock.mock.calls[0][0])).toBe("/api/jobs/j-run/cancel");
    expect(fetchMock.mock.calls[0][1]?.method).toBe("POST");
    expect(fetchMock.mock.calls[0][1]?.body).toBe('{"thread_id":"t-jobs"}');
    await waitFor(() => expect(activityMock.refreshFocus).toHaveBeenCalled());
  });

  it("highlights and scrolls to the job targeted by params.job", () => {
    renderJobsTab(
      [
        { id: "sub-1", kind: "subagent", label: "toppic", state: "RUNNING", will_wake: true },
        { id: "sub-2", kind: "subagent", label: "flashdeconv", state: "RUNNING", will_wake: true },
      ],
      { params: { job: "sub-2" } },
    );

    expect(screen.getByTestId("job-row-sub-1")).not.toHaveAttribute("data-highlighted", "true");
    expect(screen.getByTestId("job-row-sub-2")).toHaveAttribute("data-highlighted", "true");
    expect(HTMLElement.prototype.scrollIntoView).toHaveBeenCalled();
  });

  it("receives job param and highlights row when opened via useWorkspaceDock", () => {
    activityMock.focus = {
      thread_id: "t-jobs",
      state: "waiting_background",
      segment: null,
      active_run: null,
      jobs: [
        { id: "sub-1", kind: "subagent", label: "toppic", state: "RUNNING", will_wake: true },
        { id: "sub-2", kind: "subagent", label: "flashdeconv", state: "RUNNING", will_wake: true },
      ],
      wake: { pending: false },
    };

    function Harness() {
      const dock = useWorkspaceDock("t-jobs");
      return (
        <>
          <button type="button" onClick={() => dock.openTab("jobs", { job: "sub-2" })}>
            open
          </button>
          <JobsTab
            threadId="t-jobs"
            workspace="/ws"
            active={dock.open && dock.activeId === "jobs"}
            params={dock.paramsFor("jobs")}
            setParams={(next) => dock.setParamsFor("jobs", next)}
            requestFocus={() => dock.openTab("jobs")}
            insertIntoComposer={vi.fn()}
            closeDock={dock.close}
            openTab={dock.openTab}
          />
        </>
      );
    }

    render(
      <NuqsTestingAdapter searchParams="?threadId=t-jobs">
        <LangProvider>
          <Harness />
        </LangProvider>
      </NuqsTestingAdapter>,
    );

    expect(screen.getByTestId("job-row-sub-2")).not.toHaveAttribute("data-highlighted", "true");
    fireEvent.click(screen.getByText("open"));
    expect(screen.getByTestId("job-row-sub-2")).toHaveAttribute("data-highlighted", "true");
    expect(screen.getByTestId("job-row-sub-1")).not.toHaveAttribute("data-highlighted", "true");
  });
});
