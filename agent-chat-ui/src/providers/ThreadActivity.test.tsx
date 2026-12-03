// 共享轮询 → 未读圆点 / 应用内提示 / 系统通知；刷新后不对旧结束重复提示。
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { useQueryState } from "nuqs";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ThreadActivityProvider, useThreadActivity, useThreadRunState } from "./ThreadActivity";

const toastMock = vi.hoisted(() => {
  const fn = vi.fn() as ReturnType<typeof vi.fn> & { error: ReturnType<typeof vi.fn>; warning: ReturnType<typeof vi.fn> };
  fn.error = vi.fn();
  fn.warning = vi.fn();
  return fn;
});
const streamMock = vi.hoisted(() => ({
  isLoading: false,
  joinStream: vi.fn(async () => {}),
  refreshHistory: vi.fn(async () => {}),
}));
vi.mock("sonner", () => ({ toast: toastMock }));
vi.mock("./Stream", () => ({ useStreamContext: () => streamMock }));
vi.mock("@/lib/engine-ready", () => ({ useEngineReady: () => ({ engine: "ready" }) }));
vi.mock("./Thread", () => ({
  useThreads: () => ({
    threads: [
      { thread_id: "a", values: { messages: [{ type: "human", id: "m1", content: "搜库 A" }] } },
      { thread_id: "b", values: { messages: [{ type: "human", id: "m2", content: "搜库 B" }] } },
    ],
  }),
}));

const T0 = "2026-10-02T01:00:00.000000Z";
const T1 = "2026-10-02T02:00:00.000000Z";
const T2 = "2026-10-02T03:00:00.000000Z";
const T3 = "2026-10-02T04:00:00.000000Z";

let responses: unknown[] = [];
const urls: string[] = [];

function Probe() {
  const { rowStateOf } = useThreadActivity();
  return (
    <div>
      <span data-testid="a">{rowStateOf("a")}</span>
      <span data-testid="b">{rowStateOf("b")}</span>
    </div>
  );
}

function mount(search = "?threadId=b") {
  const onUrlUpdate = vi.fn();
  render(
    <NuqsTestingAdapter searchParams={search} onUrlUpdate={onUrlUpdate}>
      <ThreadActivityProvider>
        <Probe />
      </ThreadActivityProvider>
    </NuqsTestingAdapter>,
  );
  return onUrlUpdate;
}

/** 触发一轮轮询（回到前台会立即对一次）并等它落地。 */
async function poll() {
  const before = urls.length;
  await act(async () => {
    window.dispatchEvent(new Event("focus"));
  });
  await waitFor(() => expect(urls.length).toBeGreaterThan(before));
  await act(async () => {});
}

beforeEach(() => {
  responses = [];
  urls.length = 0;
  streamMock.isLoading = false;
  streamMock.joinStream.mockClear();
  streamMock.refreshHistory.mockClear();
  toastMock.mockClear();
  toastMock.error.mockClear();
  toastMock.warning.mockClear();
  window.localStorage.clear();
  document.title = "MSRyzen";
  vi.spyOn(document, "hasFocus").mockReturnValue(true);
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      urls.push(url);
      const body = responses.length > 1 ? responses.shift() : responses[0];
      return new Response(JSON.stringify(body), { status: 200 });
    }),
  );
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  delete (window as unknown as { desktop?: unknown }).desktop;
});

function stubShell(extra: Record<string, unknown> = {}) {
  const shell = { isShell: true, ...extra };
  (window as unknown as { desktop: unknown }).desktop = shell;
  return shell;
}

describe("ThreadActivityProvider", () => {
  it("首轮只作基线；之后另一个对话从运行变为完成：圆点 + 带「查看」的提示，点了切过去", async () => {
    responses = [
      { now: T1, threads: { a: { status: "busy", done_at: T0 } } },
      { now: T2, threads: { a: { done_at: T2 } } },
    ];
    const onUrlUpdate = mount();
    await waitFor(() => expect(screen.getByTestId("a")).toHaveTextContent("running"));
    expect(urls[0]).not.toContain("since=");
    expect(toastMock).not.toHaveBeenCalled();

    await poll();
    expect(urls.at(-1)).toContain(`since=${encodeURIComponent(T1)}`);
    expect(screen.getByTestId("a")).toHaveTextContent("unread");
    expect(toastMock).toHaveBeenCalledTimes(1);
    const [text, opts] = toastMock.mock.calls[0] as [string, { action: { label: string; onClick: () => void } }];
    expect(text).toBe("「搜库 A」已完成");
    expect(opts.action.label).toBe("查看");
    act(() => opts.action.onClick());
    await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=a");
  });

  it("同一对话短时间内连续变化：提示就地替换（同一 id），系统通知 15 秒内只发一次，转入待批准例外", async () => {
    const created: string[] = [];
    class FakeNotification {
      static permission = "granted";
      onclick: (() => void) | null = null;
      constructor(_title: string, opts: { body?: string }) {
        created.push(opts.body ?? "");
      }
      close() {}
    }
    vi.stubGlobal("Notification", FakeNotification);
    vi.spyOn(document, "hasFocus").mockReturnValue(false);
    window.localStorage.setItem("msryzen.notify.v1", JSON.stringify({ system: true, showTitle: true }));
    responses = [
      { now: T0, threads: { a: { status: "busy" } } },
      { now: T1, threads: { a: { status: "error", done_at: T1 } } },
      { now: T2, threads: { a: { status: "busy" } } },
      { now: T3, threads: { a: { done_at: T3 } } },
      { now: T3, threads: { a: { status: "interrupted", done_at: T3 } } },
    ];
    mount();
    await waitFor(() => expect(screen.getByTestId("a")).toHaveTextContent("running"));
    await poll();
    await poll();
    await poll();
    expect(toastMock.error).toHaveBeenCalledWith("「搜库 A」出错", expect.objectContaining({ id: "thread-activity-a" }));
    expect(toastMock).toHaveBeenCalledWith("「搜库 A」已完成", expect.objectContaining({ id: "thread-activity-a" }));
    expect(created).toEqual(["「搜库 A」出错"]);
    await poll();
    expect(toastMock.warning).toHaveBeenCalledWith("「搜库 A」需要批准", expect.objectContaining({ id: "thread-activity-a" }));
    expect(created).toEqual(["「搜库 A」出错", "「搜库 A」需要批准"]);
  });

  it("正看着的对话跑完不提示，并记为已读", async () => {
    responses = [
      { now: T0, threads: { b: { status: "busy" } } },
      { now: T2, threads: { b: { done_at: T1 } } },
    ];
    mount("?threadId=b");
    await waitFor(() => expect(screen.getByTestId("b")).toHaveTextContent("running"));
    await poll();
    expect(screen.getByTestId("b")).toHaveTextContent("idle");
    expect(toastMock).not.toHaveBeenCalled();
  });

  it("刷新后：离开期间完成的对话显示圆点，但不再弹提示", async () => {
    window.localStorage.setItem("msryzen.threadActivity.read.v1", JSON.stringify({ a: T0 }));
    responses = [{ now: T3, threads: { a: { done_at: T2 }, b: { done_at: T1 } } }];
    mount("?threadId=zz");
    await waitFor(() => expect(screen.getByTestId("a")).toHaveTextContent("unread"));
    // 从没记过的 b 以当前结束时间为基线，不算未读
    expect(screen.getByTestId("b")).toHaveTextContent("idle");
    await waitFor(() => expect(document.title).toBe("(1) MSRyzen"));
    await poll();
    expect(toastMock).not.toHaveBeenCalled();
  });

  it("窗口在后台且开了系统通知：发系统通知；关掉「显示标题」后正文不带标题", async () => {
    const created: Array<{ title: string; body?: string }> = [];
    class FakeNotification {
      static permission = "granted";
      onclick: (() => void) | null = null;
      constructor(title: string, opts: { body?: string }) {
        created.push({ title, body: opts.body });
      }
      close() {}
    }
    vi.stubGlobal("Notification", FakeNotification);
    vi.spyOn(document, "hasFocus").mockReturnValue(false);
    window.localStorage.setItem("msryzen.notify.v1", JSON.stringify({ system: true, showTitle: false }));
    responses = [
      { now: T0, threads: { a: { autosearch: 1 } } },
      { now: T1, threads: { a: { autosearch_last: "COMPLETED", done_at: T1 } } },
    ];
    mount("?threadId=a");
    await waitFor(() => expect(screen.getByTestId("a")).toHaveTextContent("running"));
    await poll();
    // 窗口在后台：正打开的对话也照样提醒
    expect(toastMock).toHaveBeenCalledWith("AutoSearch 已完成", expect.objectContaining({ description: "搜库 A" }));
    expect(created).toEqual([{ title: "MSRyzen", body: "AutoSearch 已完成" }]);
  });

  it("每 5 分钟取一次全量：已删除的对话不再计入未读，期间的结束照常提示", async () => {
    window.localStorage.setItem("msryzen.threadActivity.read.v1", JSON.stringify({ a: T0, b: T0 }));
    responses = [
      { now: T1, threads: { a: { done_at: T1 }, b: { status: "busy" } } },
      { now: T2, threads: { b: { done_at: T2 } } },
    ];
    let clock = 1_000_000;
    vi.spyOn(Date, "now").mockImplementation(() => clock);
    mount("?threadId=zz");
    await waitFor(() => expect(screen.getByTestId("a")).toHaveTextContent("unread"));
    clock += 5 * 60_000;
    await poll();
    expect(urls.at(-1)).not.toContain("since=");
    expect(screen.getByTestId("a")).toHaveTextContent("idle");
    expect(JSON.parse(window.localStorage.getItem("msryzen.threadActivity.read.v1")!)).not.toHaveProperty("a");
    expect(toastMock).toHaveBeenCalledWith("「搜库 B」已完成", expect.anything());
  });

  it("请求失败不抛错，不提示", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        urls.push(url);
        return new Response("", { status: 502 });
      }),
    );
    mount();
    await waitFor(() => expect(urls.length).toBe(1));
    expect(screen.getByTestId("a")).toHaveTextContent("idle");
    expect(toastMock).not.toHaveBeenCalled();
  });

  it("桌面外壳：默认开启系统通知，经 desktop.notify 发（tag 按对话），不用 Web Notification", async () => {
    const webCreated: string[] = [];
    class FakeNotification {
      static permission = "granted";
      constructor(_t: string, o: { body?: string }) {
        webCreated.push(o.body ?? "");
      }
    }
    vi.stubGlobal("Notification", FakeNotification);
    const notify = vi.fn(async () => true);
    stubShell({ notify, setBadge: vi.fn(async () => true) });
    vi.spyOn(document, "hasFocus").mockReturnValue(false);
    responses = [
      { now: T0, threads: { a: { status: "busy" } } },
      { now: T1, threads: { a: { status: "interrupted", done_at: T1 } } },
    ];
    mount("?threadId=zz");
    await waitFor(() => expect(screen.getByTestId("a")).toHaveTextContent("running"));
    await poll();
    expect(notify).toHaveBeenCalledTimes(1);
    expect(notify).toHaveBeenCalledWith({ title: "MSRyzen", body: "「搜库 A」需要批准", threadId: "a", tag: "thread-a" });
    expect(webCreated).toEqual([]);
  });

  it("桌面外壳：窗口在前台、或设置里关了系统通知时不发", async () => {
    const notify = vi.fn(async () => true);
    stubShell({ notify });
    window.localStorage.setItem("msryzen.notify.v1", JSON.stringify({ system: false, showTitle: true }));
    vi.spyOn(document, "hasFocus").mockReturnValue(false);
    responses = [
      { now: T0, threads: { a: { status: "busy" } } },
      { now: T1, threads: { a: { done_at: T1 } } },
    ];
    mount("?threadId=zz");
    await waitFor(() => expect(screen.getByTestId("a")).toHaveTextContent("running"));
    await poll();
    expect(toastMock).toHaveBeenCalled();
    expect(notify).not.toHaveBeenCalled();
  });

  it("旧版桌面外壳（没有 notify）：不发系统通知（由外壳主进程发），也不报错", async () => {
    const webCreated: string[] = [];
    class FakeNotification {
      static permission = "granted";
      constructor(_t: string, o: { body?: string }) {
        webCreated.push(o.body ?? "");
      }
    }
    vi.stubGlobal("Notification", FakeNotification);
    stubShell();
    window.localStorage.setItem("msryzen.notify.v1", JSON.stringify({ system: true, showTitle: true }));
    vi.spyOn(document, "hasFocus").mockReturnValue(false);
    responses = [
      { now: T0, threads: { a: { status: "busy" } } },
      { now: T1, threads: { a: { done_at: T1 } } },
    ];
    mount("?threadId=zz");
    await waitFor(() => expect(screen.getByTestId("a")).toHaveTextContent("running"));
    await poll();
    expect(toastMock).toHaveBeenCalled();
    expect(webCreated).toEqual([]);
  });

  it("桌面外壳：首轮轮询后上报角标计数（含 0，用于接管通知），之后只在变化时上报", async () => {
    const setBadge = vi.fn(async () => true);
    stubShell({ notify: vi.fn(async () => true), setBadge });
    window.localStorage.setItem("msryzen.threadActivity.read.v1", JSON.stringify({ a: T0, b: T0 }));
    responses = [
      { now: T1, threads: { a: { status: "busy" }, b: { done_at: T0 } } },
      { now: T1, threads: { a: { status: "busy" } } },
      { now: T2, threads: { a: { status: "interrupted", done_at: T2 }, b: { done_at: T2 } } },
    ];
    mount("?threadId=zz");
    await waitFor(() => expect(setBadge).toHaveBeenCalledTimes(1));
    expect(setBadge).toHaveBeenLastCalledWith({ attention: 0, error: 0, unread: 0 });
    await poll();
    expect(setBadge).toHaveBeenCalledTimes(1);
    await poll();
    await waitFor(() => expect(setBadge).toHaveBeenCalledTimes(2));
    expect(setBadge).toHaveBeenLastCalledWith({ attention: 1, error: 0, unread: 1 });
  });

  it("桌面外壳：主进程通知「有分析开始或结束」时立即刷新；卸载时取消订阅", async () => {
    let kick: (() => void) | null = null;
    const off = vi.fn();
    stubShell({
      onActivityChanged: (cb: () => void) => {
        kick = cb;
        return off;
      },
    });
    responses = [{ now: T0, threads: {} }];
    mount();
    await waitFor(() => expect(urls.length).toBe(1));
    await act(async () => {});
    await act(async () => kick!());
    await waitFor(() => expect(urls.length).toBe(2));
    cleanup();
    expect(off).toHaveBeenCalled();
  });
});

class FakeEventSource {
  static instances: FakeEventSource[] = [];
  url: string;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  closed = false;
  private listeners = new Map<string, Array<(ev: Event) => void>>();

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }
  addEventListener(type: string, cb: (ev: Event) => void) {
    const arr = this.listeners.get(type) ?? [];
    arr.push(cb);
    this.listeners.set(type, arr);
  }
  removeEventListener(type: string, cb: (ev: Event) => void) {
    const arr = this.listeners.get(type) ?? [];
    this.listeners.set(type, arr.filter((fn) => fn !== cb));
  }
  close() {
    this.closed = true;
  }
  emitOpen() {
    this.onopen?.(new Event("open"));
  }
  emitMessage(payload: unknown) {
    const ev = new MessageEvent("message", { data: JSON.stringify(payload) });
    this.onmessage?.(ev);
    for (const fn of this.listeners.get("message") ?? []) fn(ev);
  }
  emitHeartbeat() {
    const ev = new MessageEvent("heartbeat", { data: "{}" });
    for (const fn of this.listeners.get("heartbeat") ?? []) fn(ev);
  }
  emitError() {
    this.onerror?.(new Event("error"));
  }
}

function FocusProbe() {
  const { focus, jobsSignal, goalSignal, refreshFocus } = useThreadActivity();
  const runState = useThreadRunState();
  const [, setTid] = useQueryState("threadId");
  return (
    <div>
      <span data-testid="focus-state">{runState.state}</span>
      <span data-testid="focus-exit">{String(runState.exit)}</span>
      <span data-testid="focus-jobs">{runState.jobs.length}</span>
      <span data-testid="focus-wake">{String(runState.wakePending)}</span>
      <span data-testid="focus-tid">{focus?.thread_id ?? "none"}</span>
      <span data-testid="jobs-signal">{jobsSignal}</span>
      <span data-testid="goal-signal">{goalSignal}</span>
      <button type="button" data-testid="go-a" onClick={() => void setTid("a")} />
      <button type="button" data-testid="go-b" onClick={() => void setTid("b")} />
      <button type="button" data-testid="refresh-focus" onClick={() => void refreshFocus()} />
    </div>
  );
}

function mountFocus(search = "?threadId=b") {
  render(
    <NuqsTestingAdapter searchParams={search} onUrlUpdate={vi.fn()}>
      <ThreadActivityProvider>
        <Probe />
        <FocusProbe />
      </ThreadActivityProvider>
    </NuqsTestingAdapter>,
  );
}

async function flushMicrotasks(rounds = 4) {
  await act(async () => {
    for (let i = 0; i < rounds; i += 1) await Promise.resolve();
  });
}

describe("ThreadActivityProvider v2 SSE & focus", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    FakeEventSource.instances = [];
    vi.stubGlobal("EventSource", FakeEventSource);
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
  });

  it("does not reconnect or poll over 10 idle minutes while SSE heartbeats arrive every 15s", async () => {
    responses = [
      {
        version: 10,
        now: T0,
        threads: { b: { state: "ended", done_at: T0 } },
        focus: { thread_id: "b", state: "ended", segment: null, active_run: null, jobs: [], wake: { pending: false } },
      },
    ];
    mountFocus("?threadId=b");
    await flushMicrotasks();
    const es = FakeEventSource.instances[0]!;
    es.emitOpen();

    for (let elapsed = 0; elapsed < 10 * 60_000; elapsed += 15_000) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(15_000);
        es.emitHeartbeat();
      });
    }

    const activityCalls = urls.filter((u) => u.includes("/thread-activity"));
    const versionCalls = urls.filter((u) => u.includes("/activity-version"));
    expect(FakeEventSource.instances.length).toBe(1);
    expect(es.closed).toBe(false);
    expect(activityCalls.length).toBeLessThanOrEqual(1);
    expect(versionCalls.length).toBe(0);
  });

  it("falls back and reconnects SSE after 30s without heartbeat even when idle", async () => {
    responses = [
      {
        version: 10,
        now: T0,
        threads: { b: { state: "ended", done_at: T0 } },
        focus: { thread_id: "b", state: "ended", segment: null, active_run: null, jobs: [], wake: { pending: false } },
      },
    ];
    mountFocus("?threadId=b");
    await flushMicrotasks();
    const es = FakeEventSource.instances[0]!;
    es.emitOpen();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000);
      es.emitHeartbeat();
      await vi.advanceTimersByTimeAsync(15_000);
    });
    // Heartbeat reset the 30s timer, so at +15s after heartbeat it stays connected.
    expect(FakeEventSource.instances.length).toBe(1);
    expect(es.closed).toBe(false);

    // Stop heartbeats past 30s -> closes old SSE, enters fallback mode, and schedules reconnect.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000);
    });
    expect(es.closed).toBe(true);
    expect(FakeEventSource.instances.length).toBeGreaterThanOrEqual(2);
    // Idle fallback keeps zero /activity-version polling; SSE reconnect triggers full sync.
    expect(urls.filter((u) => u.includes("/activity-version")).length).toBe(0);
    const beforeOpen = urls.filter((u) => u.includes("/thread-activity")).length;
    await act(async () => {
      FakeEventSource.instances.at(-1)!.emitOpen();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(urls.filter((u) => u.includes("/thread-activity")).length).toBe(beforeOpen + 1);
  });

  it("reads focus on current thread SSE push and preserves focus across other thread deltas", async () => {
    responses = [
      {
        version: 1,
        now: T0,
        threads: { b: { state: "ended" } },
        focus: { thread_id: "b", state: "ended", segment: null, active_run: null, jobs: [], wake: { pending: false } },
      },
      {
        version: 2,
        now: T1,
        threads: { b: { state: "waiting_background" } },
        focus: {
          thread_id: "b",
          state: "waiting_background",
          segment: { run_id: "r1", kind: "user", exit: "cancelled", exit_code: "CANCELLED", started_at: T0, ended_at: T1 },
          active_run: null,
          jobs: [{ id: "j1", kind: "workflow", state: "RUNNING" }],
          wake: { pending: true },
        },
      },
      {
        version: 3,
        now: T2,
        threads: { a: { state: "running" } },
      },
    ];
    mountFocus("?threadId=b");
    await flushMicrotasks();
    const es = FakeEventSource.instances[0]!;
    es.emitOpen();

    await act(async () => {
      es.emitMessage({ thread_id: "b", version: 2, topic: "jobs" });
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(urls.at(-1)).toContain("thread_id=b");
    expect(screen.getByTestId("focus-state")).toHaveTextContent("waiting_background");
    expect(screen.getByTestId("focus-jobs")).toHaveTextContent("1");
    expect(screen.getByTestId("focus-wake")).toHaveTextContent("true");
    expect(screen.getByTestId("jobs-signal")).toHaveTextContent("1");

    await act(async () => {
      es.emitMessage({ thread_id: "a", version: 3, topic: "state" });
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(urls.at(-1)).not.toContain("thread_id=");
    expect(screen.getByTestId("focus-tid")).toHaveTextContent("b");
    expect(screen.getByTestId("focus-state")).toHaveTextContent("waiting_background");
    expect(screen.getByTestId("a")).toHaveTextContent("running");
  });

  it("forces full snapshot read on SSE gap or version jump without since param", async () => {
    responses = [
      {
        version: 5,
        now: T0,
        threads: { b: { state: "ended" } },
        focus: { thread_id: "b", state: "ended", segment: null, active_run: null, jobs: [], wake: { pending: false } },
      },
      {
        version: 9,
        now: T1,
        threads: { b: { state: "running" } },
        focus: {
          thread_id: "b",
          state: "running",
          segment: { run_id: "r2", kind: "user", exit: "normal", exit_code: null, started_at: T1, ended_at: null },
          active_run: { run_id: "r2", kind: "user", started_at: T1 },
          jobs: [],
          wake: { pending: false },
        },
      },
    ];
    mountFocus("?threadId=b");
    await flushMicrotasks();
    const es = FakeEventSource.instances[0]!;
    es.emitOpen();

    await act(async () => {
      es.emitMessage({ thread_id: "b", version: 9, gap: true, topic: "goal" });
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(urls.at(-1)).toContain("thread_id=b");
    expect(urls.at(-1)).not.toContain("since=");
    expect(screen.getByTestId("goal-signal")).toHaveTextContent("1");
  });

  it("polls /activity-version at 3s on SSE fallback ONLY for waiting_background, not running or waiting_approval", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        urls.push(url);
        if (url.includes("/activity-version")) {
          return new Response(JSON.stringify({ version: 1 }), { status: 200 });
        }
        return new Response(
          JSON.stringify({
            version: 1,
            now: T0,
            threads: { a: { state: "running" }, c: { state: "waiting_approval" } },
            focus: { thread_id: "b", state: "ended", segment: null, active_run: null, jobs: [], wake: { pending: false } },
          }),
          { status: 200 },
        );
      }),
    );
    mountFocus("?threadId=b");
    await flushMicrotasks();
    FakeEventSource.instances[0]!.emitError();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000);
    });
    expect(urls.filter((u) => u.includes("/activity-version")).length).toBe(0);
  });

  it("enters 3s /activity-version polling on waiting_background disconnect and stops on reconnect with full sync", async () => {
    let ver = 1;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        urls.push(url);
        if (url.includes("/activity-version")) {
          return new Response(JSON.stringify({ version: ver }), { status: 200 });
        }
        return new Response(
          JSON.stringify({
            version: ver,
            now: T0,
            threads: { b: { state: "waiting_background" } },
            focus: {
              thread_id: "b",
              state: "waiting_background",
              segment: null,
              active_run: null,
              jobs: [{ id: "j1", kind: "workflow", state: "RUNNING" }],
              wake: { pending: true },
            },
          }),
          { status: 200 },
        );
      }),
    );
    mountFocus("?threadId=b");
    await flushMicrotasks();
    const initialReads = urls.filter((u) => u.includes("/thread-activity")).length;

    FakeEventSource.instances[0]!.emitError();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(16_000);
    });
    expect(urls.filter((u) => u.includes("/activity-version")).length).toBeGreaterThanOrEqual(2);
    // Unchanged version skips /thread-activity fetch
    expect(urls.filter((u) => u.includes("/thread-activity")).length).toBe(initialReads);

    ver = 2;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_100);
    });
    expect(urls.filter((u) => u.includes("/thread-activity")).length).toBe(initialReads + 1);

    const latestEs = FakeEventSource.instances.at(-1)!;
    const beforeReconnect = urls.filter((u) => u.includes("/thread-activity")).length;
    await act(async () => {
      latestEs.emitOpen();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(urls.filter((u) => u.includes("/thread-activity")).length).toBe(beforeReconnect + 1);
    const verBeforeIdle = urls.filter((u) => u.includes("/activity-version")).length;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000);
    });
    expect(urls.filter((u) => u.includes("/activity-version")).length).toBe(verBeforeIdle);
  });

  it("joins active_run once per run_id and calls refreshHistory when unseen wake ends between updates", async () => {
    responses = [
      {
        version: 1,
        now: T0,
        threads: { b: { state: "running" } },
        focus: {
          thread_id: "b",
          state: "running",
          segment: { run_id: "r-wake-1", kind: "wake", exit: "normal", exit_code: null, started_at: T0, ended_at: null },
          active_run: { run_id: "r-wake-1", kind: "wake", started_at: T0 },
          jobs: [],
          wake: { pending: false },
        },
      },
      {
        version: 2,
        now: T1,
        threads: { b: { state: "running" } },
        focus: {
          thread_id: "b",
          state: "running",
          segment: { run_id: "r-wake-1", kind: "wake", exit: "normal", exit_code: null, started_at: T0, ended_at: null },
          active_run: { run_id: "r-wake-1", kind: "wake", started_at: T0 },
          jobs: [],
          wake: { pending: false },
        },
      },
      {
        version: 3,
        now: T2,
        threads: { b: { state: "ended", done_at: T2 } },
        focus: {
          thread_id: "b",
          state: "ended",
          segment: { run_id: "r-wake-fast", kind: "wake", exit: "normal", exit_code: null, started_at: T1, ended_at: T2 },
          active_run: null,
          jobs: [],
          wake: { pending: false },
        },
      },
    ];
    mountFocus("?threadId=b");
    await flushMicrotasks();
    const es = FakeEventSource.instances[0]!;
    es.emitOpen();

    expect(streamMock.joinStream).toHaveBeenCalledTimes(1);
    expect(streamMock.joinStream).toHaveBeenCalledWith("r-wake-1");

    await act(async () => {
      es.emitMessage({ thread_id: "b", version: 2, topic: "state" });
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(streamMock.joinStream).toHaveBeenCalledTimes(1);

    await act(async () => {
      es.emitMessage({ thread_id: "b", version: 3, topic: "state" });
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(streamMock.refreshHistory).toHaveBeenCalledTimes(1);
  });

  const stubBgFetch = (getFocus?: () => Record<string, unknown>) =>
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        urls.push(url);
        if (url.includes("/activity-version")) return new Response(JSON.stringify({ version: 1 }), { status: 200 });
        const focus = getFocus?.() ?? {
          thread_id: "b",
          state: "waiting_background",
          segment: null,
          active_run: null,
          jobs: [{ id: "j1", kind: "workflow", state: "RUNNING" }],
          wake: { pending: true },
        };
        return new Response(
          JSON.stringify({ version: 1, now: T0, threads: { b: { state: focus.state } }, focus }),
          { status: 200 },
        );
      }),
    );

  it("falls back to 3s /activity-version polling after 30s of SSE silence when active and stops on reconnect", async () => {
    stubBgFetch();
    mountFocus("?threadId=b");
    await flushMicrotasks();
    FakeEventSource.instances[0]!.emitOpen();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(33_500);
    });
    expect(urls.filter((u) => u.includes("/activity-version")).length).toBeGreaterThanOrEqual(2);

    const beforeReconnect = urls.filter((u) => u.includes("/thread-activity")).length;
    await act(async () => {
      FakeEventSource.instances.at(-1)!.emitOpen();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(urls.filter((u) => u.includes("/thread-activity")).length).toBe(beforeReconnect + 1);
    const verBeforeIdle = urls.filter((u) => u.includes("/activity-version")).length;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000);
    });
    expect(urls.filter((u) => u.includes("/activity-version")).length).toBe(verBeforeIdle);
  });

  it("re-arms 10s error grace fallback after an earlier disconnect recovered within 10s", async () => {
    stubBgFetch();
    mountFocus("?threadId=b");
    await flushMicrotasks();
    FakeEventSource.instances[0]!.emitOpen();
    FakeEventSource.instances[0]!.emitError();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_500);
    });
    FakeEventSource.instances.at(-1)!.emitOpen();
    await flushMicrotasks();

    const verBeforeSecondError = urls.filter((u) => u.includes("/activity-version")).length;
    FakeEventSource.instances.at(-1)!.emitError();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(13_500);
    });
    expect(urls.filter((u) => u.includes("/activity-version")).length).toBeGreaterThan(verBeforeSecondError);
  });

  it("starts 3s polling in fallback mode when state transitions from running to waiting_background", async () => {
    let phase: "running" | "waiting" = "running";
    streamMock.isLoading = true;
    stubBgFetch(() => ({
      thread_id: "b",
      state: phase === "running" ? "running" : "waiting_background",
      segment: null,
      active_run: phase === "running" ? { run_id: "r1", kind: "user", started_at: T0 } : null,
      jobs: phase === "waiting" ? [{ id: "j1", kind: "workflow", state: "RUNNING" }] : [],
      wake: { pending: false },
    }));
    const mkTree = () => (
      <NuqsTestingAdapter searchParams="?threadId=b" onUrlUpdate={vi.fn()}>
        <ThreadActivityProvider>
          <Probe />
          <FocusProbe />
        </ThreadActivityProvider>
      </NuqsTestingAdapter>
    );
    const view = render(mkTree());
    await flushMicrotasks();
    FakeEventSource.instances[0]!.emitOpen();
    FakeEventSource.instances[0]!.emitError();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(11_000);
    });
    expect(urls.filter((u) => u.includes("/activity-version")).length).toBe(0);

    phase = "waiting";
    streamMock.isLoading = false;
    view.rerender(mkTree());
    await flushMicrotasks();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(7_000);
    });
    expect(urls.filter((u) => u.includes("/activity-version")).length).toBeGreaterThanOrEqual(2);
  });

  it("refreshes current thread focus on gap or version jump even when event names another thread", async () => {
    responses = [
      {
        version: 5,
        now: T0,
        threads: { b: { state: "ended" } },
        focus: { thread_id: "b", state: "ended", segment: null, active_run: null, jobs: [], wake: { pending: false } },
      },
      {
        version: 12,
        now: T1,
        threads: { a: { state: "running" }, b: { state: "waiting_background" } },
        focus: {
          thread_id: "b",
          state: "waiting_background",
          segment: { run_id: "r-s1", kind: "user", exit: "stopped", exit_code: null, started_at: T0, ended_at: T1 },
          active_run: null,
          jobs: [{ id: "j1", kind: "workflow", state: "RUNNING" }],
          wake: { pending: true },
        },
      },
    ];
    mountFocus("?threadId=b");
    await flushMicrotasks();
    const es = FakeEventSource.instances[0]!;
    es.emitOpen();

    await act(async () => {
      es.emitMessage({ thread_id: "a", version: 12, topic: "jobs" });
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(urls.at(-1)).toContain("thread_id=b");
    expect(urls.at(-1)).not.toContain("since=");
    expect(screen.getByTestId("focus-state")).toHaveTextContent("waiting_background");
    expect(screen.getByTestId("focus-exit")).toHaveTextContent("stopped");
  });

  it("clears joined run tracking on thread switch so returning to a still-running thread re-joins", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        urls.push(url);
        const tid = url.includes("thread_id=b") ? "b" : "a";
        return new Response(
          JSON.stringify({
            version: 1,
            now: T0,
            threads: { [tid]: { state: "running" } },
            focus: {
              thread_id: tid,
              state: "running",
              segment: { run_id: `r-${tid}`, kind: "user", exit: null, exit_code: null, started_at: T0, ended_at: null },
              active_run: { run_id: `r-${tid}`, kind: "user", started_at: T0 },
              jobs: [],
              wake: { pending: false },
            },
          }),
          { status: 200 },
        );
      }),
    );
    mountFocus("?threadId=a");
    await flushMicrotasks();
    expect(streamMock.joinStream).toHaveBeenCalledWith("r-a");

    await act(async () => {
      screen.getByTestId("go-b").click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(streamMock.joinStream).toHaveBeenCalledWith("r-b");

    streamMock.joinStream.mockClear();
    await act(async () => {
      screen.getByTestId("go-a").click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(streamMock.joinStream).toHaveBeenCalledWith("r-a");
  });

  it("polls /activity-version at 3s during waiting_background fallback even when page is hidden", async () => {
    vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden");
    stubBgFetch();
    mountFocus("?threadId=b");
    await flushMicrotasks();
    FakeEventSource.instances[0]!.emitError();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(16_500);
    });
    expect(urls.filter((u) => u.includes("/activity-version")).length).toBeGreaterThanOrEqual(2);
  });

  it("calls refreshHistory when segment starts null and done_at advances on unseen background wake", async () => {
    responses = [
      {
        version: 1,
        now: T0,
        threads: { b: { state: "waiting_background", done_at: T0 } },
        focus: { thread_id: "b", state: "waiting_background", segment: null, active_run: null, jobs: [], wake: { pending: false }, done_at: T0 },
      },
      {
        version: 2,
        now: T1,
        threads: { b: { state: "ended", done_at: T1 } },
        focus: { thread_id: "b", state: "ended", segment: null, active_run: null, jobs: [], wake: { pending: false }, done_at: T1 },
      },
    ];
    mountFocus("?threadId=b");
    await flushMicrotasks();
    const es = FakeEventSource.instances[0]!;
    es.emitOpen();

    await act(async () => {
      es.emitMessage({ thread_id: "b", version: 2, topic: "state" });
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(streamMock.refreshHistory).toHaveBeenCalledTimes(1);
  });

  it("refreshFocus immediately fetches /thread-activity with thread_id and updates exit state", async () => {
    responses = [
      { version: 1, now: T0, threads: { b: { state: "running" } }, focus: { thread_id: "b", state: "running", segment: null, active_run: null, jobs: [], wake: { pending: false } } },
      { version: 2, now: T1, threads: { b: { state: "waiting_background" } }, focus: { thread_id: "b", state: "waiting_background", segment: { run_id: "r1", kind: "user", exit: "stopped", exit_code: "USER_STOP", started_at: T0, ended_at: T1 }, active_run: null, jobs: [{ id: "j1", kind: "workflow", state: "RUNNING" }], wake: { pending: false } } },
    ];
    mountFocus("?threadId=b");
    await flushMicrotasks();
    FakeEventSource.instances[0]!.emitOpen();
    const before = urls.filter((u) => u.includes("/thread-activity")).length;
    await act(async () => {
      screen.getByTestId("refresh-focus").click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(urls.filter((u) => u.includes("/thread-activity")).length).toBe(before + 1);
    expect(urls.at(-1)).toContain("thread_id=b");
    expect(screen.getByTestId("focus-exit")).toHaveTextContent("stopped");
  });
});
