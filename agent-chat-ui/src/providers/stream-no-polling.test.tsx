import { act, cleanup, render } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { useThreadGoal } from "@/components/thread/chat/useThreadGoal";
import { useDockAutoFocus } from "@/components/thread/shell/useDockAutoFocus";
import { useTreePoller } from "@/hooks/useTreePoller";
import { useOtherTabRunStates } from "@/components/thread/panels/workbench/hooks/useOtherTabRunStates";
import { StreamProvider } from "./Stream";
import { ThreadActivityProvider } from "./ThreadActivity";

const sdk = vi.hoisted(() => ({
  isLoading: false,
  runsList: vi.fn(async () => []),
  runsCancel: vi.fn(async () => {}),
  joinStream: vi.fn(async () => {}),
}));

vi.mock("@langchain/langgraph-sdk/react", () => ({
  useStream: () => ({
    values: { messages: [] },
    messages: [],
    interrupt: undefined,
    isLoading: sdk.isLoading,
    submit: vi.fn(),
    stop: vi.fn(),
    joinStream: sdk.joinStream,
    client: {
      threads: { updateState: vi.fn(), getState: vi.fn(async () => ({})), get: vi.fn(async () => ({ metadata: {} })) },
      runs: { list: sdk.runsList, cancel: sdk.runsCancel },
    },
  }),
}));

vi.mock("@langchain/langgraph-sdk", () => ({
  Client: class {
    threads = { get: vi.fn(async () => ({ metadata: {} })), getHistory: vi.fn(async () => []) };
    runs = { list: sdk.runsList, cancel: sdk.runsCancel };
  },
}));

vi.mock("@/hooks/useLiteThreadState", () => ({ useLiteThreadState: () => undefined }));
vi.mock("@/hooks/useServerHistory", () => ({ useServerHistory: () => ({ data: [] }) }));
vi.mock("@/hooks/useStoppedHistory", () => ({
  useStoppedHistory: () => ({ onStop: vi.fn(), refreshHistory: vi.fn(), clearStopped: vi.fn() }),
}));
vi.mock("@/hooks/useThreadDigest", () => ({ useThreadDigest: () => ({ digest: null, refresh: vi.fn() }) }));
vi.mock("./Thread", () => ({ useThreads: () => ({ threads: [], surfaceThread: vi.fn() }) }));
vi.mock("@/lib/engine-ready", () => ({ useEngineReady: () => ({ engine: "ready", viewerReady: true }) }));
vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }));

class FakeEventSource {
  static instances: FakeEventSource[] = [];
  url: string;
  readyState = 1;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  private listeners = new Map<string, Set<(ev: Event) => void>>();
  private hbTimer: ReturnType<typeof setInterval>;

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
    queueMicrotask(() => {
      this.onopen?.(new Event("open"));
      this.onmessage?.(new MessageEvent("message", { data: JSON.stringify({ version: 1 }) }));
    });
    this.hbTimer = setInterval(() => {
      for (const fn of this.listeners.get("heartbeat") ?? []) {
        fn(new MessageEvent("heartbeat", { data: "{}" }));
      }
    }, 15_000);
  }

  addEventListener(type: string, fn: (ev: Event) => void) {
    const set = this.listeners.get(type) ?? new Set();
    set.add(fn);
    this.listeners.set(type, set);
  }

  removeEventListener(type: string, fn: (ev: Event) => void) {
    this.listeners.get(type)?.delete(fn);
  }

  close() {
    this.readyState = 2;
    clearInterval(this.hbTimer);
  }
}

function Probe() {
  const { trees } = useTreePoller("t-idle");
  useThreadGoal("t-idle");
  useDockAutoFocus({
    threadId: "t-idle",
    trees,
    messages: [],
    hasUserSubmittedRef: { current: false },
    dock: { open: false, activeId: "workbench", userSwitched: false, openTab: vi.fn() } as never,
    isLoading: false,
    historyLoading: false,
  });
  useOtherTabRunStates("t-idle", [{ tab_id: "tab-2", panel: "bottom-up", steps: [{ step_id: "s1", tool: "topfd" }] }] as never, "tab-1");
  return null;
}

function requestUrl(input: RequestInfo | URL): string {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.href;
  return input.url;
}

describe("idle thread zero-polling contract", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    FakeEventSource.instances = [];
    sdk.isLoading = false;
    sdk.runsList.mockClear();
    sdk.runsCancel.mockClear();
    sdk.joinStream.mockClear();
    vi.stubGlobal("EventSource", FakeEventSource);
    vi.stubEnv("NEXT_PUBLIC_API_URL", "http://backend");
    vi.stubEnv("NEXT_PUBLIC_ASSISTANT_ID", "topdown_agent");
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("makes zero runs.list, zero /activity-version, zero /autosearch, and <=1 /thread-activity & /api/trees over 10 idle minutes", async () => {
    const counts = new Map<string, number>();
    const bump = (key: string) => counts.set(key, (counts.get(key) ?? 0) + 1);

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = requestUrl(input);
        if (url.includes("/api/thread-activity")) {
          bump("thread-activity");
          return new Response(
            JSON.stringify({
              version: 1,
              now: "2026-11-23T00:00:00.000000Z",
              threads: {},
              focus: {
                thread_id: "t-idle",
                state: "ended",
                request_id: null,
                segment: null,
                active_run: null,
                wake: { pending: false, job_ids: [] },
                jobs: [],
              },
            }),
            { status: 200 },
          );
        }
        if (url.includes("/api/activity-version")) {
          bump("activity-version");
          return new Response(JSON.stringify({ version: 1, now: "2026-11-23T00:00:00Z" }), { status: 200 });
        }
        if (url.includes("/api/trees")) {
          bump("trees");
          return new Response(JSON.stringify({ trees: [] }), { status: 200 });
        }
        if (url.includes("autosearch")) {
          bump("autosearch");
          return new Response(JSON.stringify({ runs: [] }), { status: 200 });
        }
        return new Response(JSON.stringify({ goal: null, available: false, steps: {} }), { status: 200 });
      }),
    );

    render(
      <LangProvider>
        <NuqsTestingAdapter searchParams="?threadId=t-idle">
          <StreamProvider>
            <ThreadActivityProvider>
              <Probe />
            </ThreadActivityProvider>
          </StreamProvider>
        </NuqsTestingAdapter>
      </LangProvider>,
    );

    await act(async () => {
      await vi.advanceTimersByTimeAsync(100);
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10 * 60_000);
    });

    expect(sdk.runsList).not.toHaveBeenCalled();
    expect(counts.get("thread-activity") ?? 0).toBeLessThanOrEqual(1);
    expect(counts.get("activity-version") ?? 0).toBe(0);
    expect(counts.get("trees") ?? 0).toBeLessThanOrEqual(1);
    expect(counts.get("autosearch") ?? 0).toBe(0);
  });

  it("does not call /stop or runs.cancel when unmounting StreamProvider while running (C1)", async () => {
    const fetchMock = vi.fn(async (_input: RequestInfo | URL) => new Response(JSON.stringify({}), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    sdk.isLoading = true;

    const view = render(
      <LangProvider>
        <NuqsTestingAdapter searchParams="?threadId=t-running">
          <StreamProvider>
            <div data-testid="running-child" />
          </StreamProvider>
        </NuqsTestingAdapter>
      </LangProvider>,
    );

    await act(async () => {
      await Promise.resolve();
    });
    view.unmount();

    const stopCalls = fetchMock.mock.calls.filter((call) => requestUrl(call[0]).includes("/stop"));
    expect(stopCalls).toHaveLength(0);
    expect(sdk.runsCancel).not.toHaveBeenCalled();
  });
});
