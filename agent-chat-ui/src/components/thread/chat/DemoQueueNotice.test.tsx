import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { DemoQueueNotice } from "./DemoQueueNotice";

function response(value: unknown) {
  return new Response(JSON.stringify(value), { headers: { "content-type": "application/json" } });
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

it("shows and updates the number ahead while a follow-up waits", async () => {
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(response({ status: "queued", ahead: 2 }))
    .mockResolvedValueOnce(response({ status: "queued", ahead: 1 }))
    .mockResolvedValue(response({ status: "idle" }));
  vi.stubGlobal("fetch", fetchMock);

  render(<DemoQueueNotice threadId="demo-1" isLoading />);
  expect(await screen.findByText("排队中，前面还有 2 个")).toBeInTheDocument();
  expect(await screen.findByText("排队中，前面还有 1 个", {}, { timeout: 3000 })).toBeInTheDocument();
  await waitFor(() => expect(screen.queryByRole("status")).not.toBeInTheDocument(), { timeout: 3000 });
  expect(fetchMock.mock.calls[0][0]).toBe("/api/demo-presets/queue/demo-1");
});

it("does not poll when no run is pending", () => {
  const fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
  const { container } = render(<DemoQueueNotice threadId="ordinary" isLoading={false} />);
  expect(fetchMock).not.toHaveBeenCalled();
  expect(container.textContent).toBe("");
});

it("stops asking the demo queue after an ordinary session is identified", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    let activityCalls = 0;
    const fetchMock = vi.fn((url: string) => {
      if (url.includes("/demo-presets/queue/")) return Promise.resolve(response({ status: "ordinary" }));
      activityCalls += 1;
      const runStatus = activityCalls < 2 ? "pending" : "running";
      return Promise.resolve(response({ focus: { thread_id: "ordinary", state: "ended", run_status: runStatus } }));
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<DemoQueueNotice threadId="ordinary" isLoading />);
    await waitFor(() => expect(activityCalls).toBe(2));
    await vi.advanceTimersByTimeAsync(10_000);
    const urls = fetchMock.mock.calls.map((call) => String(call[0]));
    expect(urls.filter((url) => url.includes("/demo-presets/queue/"))).toHaveLength(1);
    expect(urls.filter((url) => url === "/api/thread-activity?thread_id=ordinary")).toHaveLength(2);
    expect(urls.some((url) => url.includes("/runs"))).toBe(false);
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  } finally {
    vi.useRealTimers();
  }
});

it("explains a queued demo follow-up with the slot limit", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response({ status: "queued", ahead: 3, limit: 4 })));
  render(<DemoQueueNotice threadId="demo-1" isLoading />);
  expect(await screen.findByText(
    "服务器繁忙：其他审稿人的任务正在运行（最多同时 4 个），前面还有 3 个。有空位时会自动发送你的消息，请保持页面打开。",
  )).toBeInTheDocument();
});

it("explains a queued demo follow-up and pending run in en", async () => {
  window.localStorage.setItem("td.lang", "en");
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response({ status: "queued", ahead: 3, limit: 4 })));
  const view = render(<LangProvider><DemoQueueNotice threadId="demo-1" isLoading /></LangProvider>);
  expect(await screen.findByText(
    "Server busy: other reviewers' tasks are running (up to 4 at a time). 3 ahead of you. "
    + "Your message will be sent automatically when a slot opens — please keep this page open.",
  )).toBeInTheDocument();
  view.unmount();

  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    vi.stubGlobal("fetch", vi.fn((url: string) => Promise.resolve(
      response(
        url.includes("/demo-presets/queue/")
          ? { status: "ordinary" }
          : { focus: { thread_id: "ordinary", state: "ended", run_status: "pending" } },
      ),
    )));
    render(<LangProvider><DemoQueueNotice threadId="ordinary" isLoading /></LangProvider>);
    await vi.advanceTimersByTimeAsync(2500);
    expect(await screen.findByText(
      "Server busy: all task slots are in use by other tasks. Your request is queued and will start automatically when a slot opens.",
    )).toBeInTheDocument();
  } finally {
    vi.useRealTimers();
  }
});

it("tells an ordinary conversation its run is waiting for a free slot via thread-activity", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    const fetchMock = vi.fn((url: string) => Promise.resolve(
      response(
        url.includes("/demo-presets/queue/")
          ? { status: "ordinary" }
          : { focus: { thread_id: "ordinary", state: "ended", run_status: "pending" } },
      ),
    ));
    vi.stubGlobal("fetch", fetchMock);
    render(<DemoQueueNotice threadId="ordinary" isLoading />);
    await vi.advanceTimersByTimeAsync(2500);
    expect(await screen.findByText(
      "服务器繁忙：运行名额都被其他任务占用。你的请求已排队，有空位时会自动开始。",
    )).toBeInTheDocument();
    const urls = fetchMock.mock.calls.map((call) => String(call[0]));
    expect(urls.some((url) => url === "/api/thread-activity?thread_id=ordinary")).toBe(true);
    expect(urls.some((url) => url.includes("/runs"))).toBe(false);
  } finally {
    vi.useRealTimers();
  }
});

it("does not call a run waiting while another run of the thread is running", async () => {
  const fetchMock = vi.fn((url: string) => Promise.resolve(
    response(
      url.includes("/demo-presets/queue/")
        ? { status: "idle" }
        : { focus: { thread_id: "demo-1", state: "running", run_status: "running" } },
    ),
  ));
  vi.stubGlobal("fetch", fetchMock);
  render(<DemoQueueNotice threadId="demo-1" isLoading />);
  await waitFor(() => expect(fetchMock.mock.calls.length).toBeGreaterThanOrEqual(2));
  expect(screen.queryByRole("status")).not.toBeInTheDocument();
});

it("does not show a previous thread's late queue response", async () => {
  let finishFirst: (value: Response) => void = () => {};
  const fetchMock = vi.fn()
    .mockImplementationOnce(() => new Promise<Response>((resolve) => { finishFirst = resolve; }))
    .mockResolvedValue(response({ status: "idle" }));
  vi.stubGlobal("fetch", fetchMock);
  const { rerender } = render(<DemoQueueNotice threadId="demo-1" isLoading />);
  await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
  rerender(<DemoQueueNotice threadId="ordinary" isLoading />);
  await waitFor(() => expect(
    fetchMock.mock.calls.some((call) => String(call[0]).includes("/demo-presets/queue/ordinary")),
  ).toBe(true));
  finishFirst(response({ status: "queued", ahead: 5 }));
  await waitFor(() => expect(screen.queryByRole("status")).not.toBeInTheDocument());
});

it("stops checking once a demo thread's follow-up is no longer queued", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    const fetchMock = vi.fn((url: string) => Promise.resolve(
      response(url.includes("/demo-presets/queue/") ? { status: "idle" } : { focus: { thread_id: "demo-1", state: "ended" } }),
    ))
      .mockResolvedValueOnce(response({ status: "queued", ahead: 1 }));
    vi.stubGlobal("fetch", fetchMock);
    render(<DemoQueueNotice threadId="demo-1" isLoading />);
    expect(await screen.findByText("排队中，前面还有 1 个")).toBeInTheDocument();
    await vi.advanceTimersByTimeAsync(5_000);
    expect(fetchMock).toHaveBeenCalledTimes(6);
    await vi.advanceTimersByTimeAsync(10 * 60_000);
    expect(fetchMock).toHaveBeenCalledTimes(6);
    const urls = fetchMock.mock.calls.map((call) => String(call[0]));
    expect(urls.filter((url) => url.includes("/demo-presets/queue/"))).toHaveLength(2);
    expect(urls.filter((url) => url === "/api/thread-activity?thread_id=demo-1")).toHaveLength(4);
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  } finally {
    vi.useRealTimers();
  }
});

it("rechecks thread-activity after a demo follow-up dequeues and shows pending if the run later queues", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    let activityCalls = 0;
    let queueCalls = 0;
    const fetchMock = vi.fn((url: string) => {
      if (url.includes("/demo-presets/queue/")) {
        queueCalls += 1;
        return Promise.resolve(response(queueCalls === 1 ? { status: "queued", ahead: 1 } : { status: "idle" }));
      }
      activityCalls += 1;
      const runStatus = activityCalls >= 3 ? "pending" : undefined;
      return Promise.resolve(response({
        focus: { thread_id: "demo-1", state: runStatus ? "running" : "ended", ...(runStatus ? { run_status: runStatus } : {}) },
      }));
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<DemoQueueNotice threadId="demo-1" isLoading />);
    expect(await screen.findByText("排队中，前面还有 1 个")).toBeInTheDocument();
    await vi.advanceTimersByTimeAsync(7000);
    expect(await screen.findByText(
      "服务器繁忙：运行名额都被其他任务占用。你的请求已排队，有空位时会自动开始。",
    )).toBeInTheDocument();
  } finally {
    vi.useRealTimers();
  }
});

it("stops checking after a failed queue read", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    const fetchMock = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    vi.stubGlobal("fetch", fetchMock);
    render(<DemoQueueNotice threadId="demo-1" isLoading />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    await vi.advanceTimersByTimeAsync(10 * 60_000);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  } finally {
    vi.useRealTimers();
  }
});

it("a first idle answer can come before the follow-up is queued: checks again and shows the position", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    const fetchMock = vi.fn((url: string) => {
      if (!url.includes("/demo-presets/queue/")) {
        return Promise.resolve(response({ focus: { thread_id: "demo-1", state: "ended" } }));
      }
      return Promise.resolve(response({ status: "idle" }));
    })
      .mockResolvedValueOnce(response({ status: "idle" }))
      .mockResolvedValueOnce(response({ focus: { thread_id: "demo-1", state: "ended" } }))
      .mockResolvedValueOnce(response({ status: "queued", ahead: 1 }))
      .mockResolvedValue(response({ status: "queued", ahead: 1 }));
    vi.stubGlobal("fetch", fetchMock);
    render(<DemoQueueNotice threadId="demo-1" isLoading />);
    await vi.advanceTimersByTimeAsync(1000);
    expect(await screen.findByText("排队中，前面还有 1 个")).toBeInTheDocument();
  } finally {
    vi.useRealTimers();
  }
});

it("a demo thread that never gets queued is checked a few times only", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    const fetchMock = vi.fn((url: string) => Promise.resolve(
      response(url.includes("/demo-presets/queue/") ? { status: "idle" } : { focus: { thread_id: "demo-1", state: "ended" } }),
    ));
    vi.stubGlobal("fetch", fetchMock);
    render(<DemoQueueNotice threadId="demo-1" isLoading />);
    await vi.advanceTimersByTimeAsync(10 * 60_000);
    const queueCalls = fetchMock.mock.calls.filter((call) => String(call[0]).includes("/demo-presets/queue/"));
    expect(queueCalls.length).toBeGreaterThan(1);
    expect(queueCalls.length).toBeLessThanOrEqual(5);
    expect(fetchMock.mock.calls.length).toBeLessThanOrEqual(10);
  } finally {
    vi.useRealTimers();
  }
});
