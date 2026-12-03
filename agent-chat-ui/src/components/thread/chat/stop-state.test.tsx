import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import type { AIMessage, Message, ToolMessage } from "@langchain/langgraph-sdk";
import { afterEach, describe, expect, it, vi } from "vitest";

const streamMock = vi.hoisted(() => ({
  isLoading: false,
  messages: [] as Message[],
  values: { messages: [] as Message[], ui: [] },
  interrupt: undefined as unknown,
  jobNodeStates: new Map<string, { status: string; job_group_id?: string | null; root_id?: string | null }>(),
  getMessagesMetadata: () => undefined,
  setBranch: () => {},
  submit: vi.fn(),
  stop: vi.fn(),
  refreshHistory: vi.fn(async () => {}),
  client: {
    threads: {
      get: vi.fn(async () => ({ metadata: {} })),
    },
    runs: {
      list: vi.fn(async () => [{ run_id: "run-1", status: "running" }]),
      cancel: vi.fn(async () => {}),
    },
  },
}));

const activityMock = vi.hoisted(() => ({
  focus: null as {
    thread_id: string;
    state: "running" | "waiting_background" | "waiting_approval" | "ended";
    segment: { run_id: string | null; kind: string | null; exit?: string | null } | null;
    active_run: { run_id: string; kind: string; started_at: string | null } | null;
    jobs: Array<{ id: string; kind: string; label?: string | null; state: string }>;
    wake: { pending: boolean };
  } | null,
  runState: {
    state: "ended" as "running" | "waiting_background" | "waiting_approval" | "ended",
    exit: null as string | null,
    exitCode: null as string | null,
    jobs: [] as Array<{ id: string; kind: string; label?: string | null; state: string }>,
    wakePending: false,
  },
  refreshFocus: vi.fn(async () => {}),
}));

vi.mock("@/providers/Stream", () => ({ useStreamContext: () => streamMock }));
vi.mock("@/providers/Thread", () => ({ useThreads: () => ({ surfaceThread: vi.fn() }) }));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({
    focus: activityMock.focus,
    refreshFocus: activityMock.refreshFocus,
    jobsSignal: 0,
    goalSignal: 0,
  }),
  useThreadRunState: () => activityMock.runState,
}));
vi.mock("sonner", () => ({ toast: { error: vi.fn() } }));
vi.mock("nuqs", () => ({
  useQueryState: () => [false, () => {}],
  parseAsBoolean: { withDefault: () => ({}) },
}));
vi.mock("use-stick-to-bottom", () => ({
  StickToBottom: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  useStickToBottomContext: () => ({
    scrollRef: { current: null },
    contentRef: vi.fn(),
    isAtBottom: true,
    stopScroll: vi.fn(),
    scrollToBottom: vi.fn(),
  }),
}));
vi.mock("@/hooks/use-file-upload", () => ({
  useFileUpload: () => ({
    contentBlocks: [],
    setContentBlocks: vi.fn(),
    dropRef: { current: null },
    removeBlock: vi.fn(),
    dragOver: false,
    handlePaste: vi.fn(),
  }),
}));
vi.mock("@/hooks/use-skill-picker", () => ({ useSkillPicker: () => ({}) }));
vi.mock("@/lib/session-title", () => ({ useTitleOverrideVersion: vi.fn(), getTitleOverride: vi.fn() }));
vi.mock("./useDefaultProject", () => ({ useDefaultProject: vi.fn() }));
vi.mock("../shell/useMessageWindow", () => ({ useMessageWindow: () => ({ items: streamMock.messages }) }));
vi.mock("../shell/HistoryTop", () => ({ HistoryTop: () => null }));
vi.mock("./DemoQueueNotice", () => ({ DemoQueueNotice: () => null }));
vi.mock("./DemoPresets", () => ({ DemoPresets: () => null }));
vi.mock("./ProjectPicker", () => ({ ProjectPicker: () => null }));
vi.mock("./ThreadMenu", () => ({ ThreadMenu: () => null }));
vi.mock("./ViewerHubButton", () => ({ ViewerHubButton: () => null }));
vi.mock("../../settings/SettingsSheet", () => ({ SettingsButton: () => null }));
vi.mock("../agent-inbox", () => ({ ThreadView: () => null }));

import { ArtifactProvider } from "@/components/thread/artifact";
import { LangProvider } from "@/i18n";
import { extractActiveConversions } from "@/lib/background-tasks";
import { ActivitySegment, activityRuns } from "../messages/activity-segment";
import { deriveToolStatus, ToolCalls } from "../messages/tool-calls";
import { ChatColumn } from "./ChatColumn";
import { MessageList } from "./MessageList";
import { useChatSubmit } from "./useChatSubmit";

const humanMsg = (id: string, content: string): Message =>
  ({ type: "human", id, content }) as Message;

const aiCallMsg = (id: string, callId: string, name: string, args: Record<string, unknown>): AIMessage =>
  ({
    type: "ai",
    id,
    content: "",
    tool_calls: [{ id: callId, name, args, type: "tool_call" }],
  }) as unknown as AIMessage;

const toolMsg = (id: string, callId: string, name: string, content: string, extra: Record<string, unknown> = {}): ToolMessage =>
  ({ type: "tool", id, tool_call_id: callId, name, content, ...extra }) as unknown as ToolMessage;

function renderChat(dockOpenTab = vi.fn(), runningSweepCount = 0) {
  return render(
    <LangProvider>
      <ArtifactProvider>
        <ChatColumn
          {...({
            threadId: "t-stop",
            threadConfig: { config: { workspace: "/tmp/ws" }, isReady: true, setWorkspace: vi.fn() },
            chatHistoryOpen: true,
            setChatHistoryOpen: vi.fn(),
            onNewChat: vi.fn(),
            onDemoStarted: vi.fn(),
            input: "",
            setInput: vi.fn(),
            citedFiles: [],
            setCitedFiles: vi.fn(),
            artifactContext: {},
            dock: { open: false, activeId: "workbench", openTab: dockOpenTab },
            runningBadgeCount: 0,
            runningSweepCount,
            hasUserSubmittedRef: { current: false },
          } as any)}
        />
      </ArtifactProvider>
    </LangProvider>,
  );
}

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  window.localStorage.clear();
  streamMock.isLoading = false;
  streamMock.messages = [];
  streamMock.values = { messages: [], ui: [] };
  streamMock.interrupt = undefined;
  streamMock.jobNodeStates = new Map();
  streamMock.submit.mockClear();
  streamMock.stop.mockClear();
  streamMock.refreshHistory.mockClear();
  streamMock.client.runs.list.mockReset();
  streamMock.client.runs.list.mockResolvedValue([{ run_id: "run-1", status: "running" }]);
  streamMock.client.runs.cancel.mockReset();
  streamMock.client.runs.cancel.mockResolvedValue(undefined);
  activityMock.focus = null;
  activityMock.runState = { state: "ended", exit: null, exitCode: null, jobs: [], wakePending: false };
  activityMock.refreshFocus.mockReset();
  activityMock.refreshFocus.mockResolvedValue(undefined);
});

function submitArgs(threadId: string | null = "t-stop") {
  return {
    threadId,
    workspaceReady: true,
    workspace: "/tmp/ws",
    input: "",
    setInput: vi.fn(),
    contentBlocks: [],
    setContentBlocks: vi.fn(),
    msFiles: [],
    setMsFiles: vi.fn(),
    hiddenContext: null,
    setHiddenContext: vi.fn(),
    artifactContext: {},
    resolvedApprovalMode: "auto" as const,
    hasUserSubmittedRef: { current: false },
  };
}

function requestUrl(input: RequestInfo | URL): string {
  if (typeof input === "string") return input;
  return input instanceof URL ? input.href : input.url;
}

describe("handleCancel uses POST /threads/{id}/stop before stream.stop", () => {
  it("posts /stop with focus.active_run.run_id before stream.stop, refreshHistory, and refreshFocus without runs.list", async () => {
    const order: string[] = [];
    const fetchCalls: Array<{ url: string; method?: string; body?: string }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = requestUrl(input);
        fetchCalls.push({ url, method: init?.method, body: typeof init?.body === "string" ? init.body : undefined });
        order.push("post-stop");
        return new Response(JSON.stringify({ thread_id: "t-stop", stopped: true }), { status: 200 });
      }),
    );
    streamMock.stop.mockImplementation(() => {
      order.push("stop");
    });
    streamMock.refreshHistory.mockImplementation(async () => {
      order.push("refresh-history");
    });
    activityMock.refreshFocus.mockImplementation(async () => {
      order.push("refresh-focus");
    });
    activityMock.focus = {
      thread_id: "t-stop",
      state: "running",
      segment: { run_id: "run-focus-1", kind: "user", exit: null },
      active_run: { run_id: "run-focus-1", kind: "user", started_at: "2026-11-23T00:00:00Z" },
      jobs: [],
      wake: { pending: false },
    };

    const { result } = renderHook(() => useChatSubmit(submitArgs()));

    await act(async () => {
      await result.current.handleCancel();
    });

    expect(fetchCalls).toEqual([
      {
        url: "/api/threads/t-stop/stop",
        method: "POST",
        body: JSON.stringify({ run_id: "run-focus-1" }),
      },
    ]);
    expect(order).toEqual(["post-stop", "stop", "refresh-history", "refresh-focus"]);
    expect(streamMock.client.runs.list).not.toHaveBeenCalled();
    expect(streamMock.client.runs.cancel).not.toHaveBeenCalled();
  });

  it("sends run_id: null when focus has no active_run", async () => {
    const fetchMock = vi.fn(
      async () => new Response(JSON.stringify({ thread_id: "t-stop", stopped: true }), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useChatSubmit(submitArgs()));
    await act(async () => {
      await result.current.handleCancel();
    });

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/threads/t-stop/stop",
      expect.objectContaining({ method: "POST", body: JSON.stringify({ run_id: null }) }),
    );
  });

  it.each([
    [410, { code: "THREAD_DELETED", message: "conversation t-stop was deleted" }],
    [404, { code: "THREAD_NOT_FOUND", message: "no conversation t-stop" }],
  ])("shows toast error and never falls back to runs.cancel when POST /stop returns %i", async (status, payload) => {
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify(payload), { status })),
    );

    const { result } = renderHook(() => useChatSubmit(submitArgs()));
    await act(async () => {
      await result.current.handleCancel();
    });

    expect(toast.error).toHaveBeenCalledWith("请求失败", { description: payload.message });
    expect(streamMock.client.runs.list).not.toHaveBeenCalled();
    expect(streamMock.client.runs.cancel).not.toHaveBeenCalled();
    expect(streamMock.stop).toHaveBeenCalledTimes(1);
    expect(streamMock.refreshHistory).toHaveBeenCalledTimes(1);
    expect(activityMock.refreshFocus).toHaveBeenCalledTimes(1);
  });

  it("does not cancel running background jobs when stopping a reply (C2)", async () => {
    const requestedUrls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = requestUrl(input);
        requestedUrls.push(url);
        if (url.includes("/demo-presets")) {
          return new Response(JSON.stringify({ presets: [], models: [] }), { status: 200 });
        }
        return new Response(JSON.stringify({ thread_id: "t-stop", stopped: true }), { status: 200 });
      }),
    );
    streamMock.isLoading = true;
    activityMock.focus = {
      thread_id: "t-stop",
      state: "running",
      segment: { run_id: "run-1", kind: "user", exit: null },
      active_run: { run_id: "run-1", kind: "user", started_at: "2026-11-23T00:00:00Z" },
      jobs: [{ id: "wf-1", kind: "workflow", label: "TopPIC", state: "RUNNING" }],
      wake: { pending: false },
    };
    activityMock.runState = {
      state: "running",
      exit: null,
      exitCode: null,
      jobs: activityMock.focus.jobs,
      wakePending: false,
    };

    renderChat();
    fireEvent.click(await screen.findByTestId("composer-stop"));

    await waitFor(() => expect(requestedUrls).toContain("/api/threads/t-stop/stop"));
    expect(requestedUrls.some((u) => u.includes("/jobs/") && u.includes("/cancel"))).toBe(false);
    expect(streamMock.client.runs.cancel).not.toHaveBeenCalled();
  });

  it.each([
    [200, { thread_id: "t-A", stopped: true }],
    [410, { code: "THREAD_DELETED", message: "conversation t-A was deleted" }],
  ])("P0: skips stream.stop, refreshHistory, refreshFocus, and toast when switching to running thread B while /stop (%i) is in flight", async (status, payload) => {
    vi.useFakeTimers();
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    vi.stubGlobal(
      "fetch",
      vi.fn(
        () =>
          new Promise<Response>((resolve) => {
            setTimeout(() => resolve(new Response(JSON.stringify(payload), { status })), 500);
          }),
      ),
    );

    streamMock.isLoading = true;
    const { result, rerender } = renderHook(
      ({ tid }: { tid: string }) => useChatSubmit(submitArgs(tid)),
      { initialProps: { tid: "t-A" } },
    );

    let pendingStop!: Promise<void>;
    act(() => {
      pendingStop = result.current.handleCancel();
    });

    // Switch to running thread B while thread A's /stop request is still in flight.
    streamMock.isLoading = true;
    rerender({ tid: "t-B" });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(500);
      await pendingStop;
    });

    expect(streamMock.stop).not.toHaveBeenCalled();
    expect(streamMock.refreshHistory).not.toHaveBeenCalled();
    expect(activityMock.refreshFocus).not.toHaveBeenCalled();
    expect(toast.error).not.toHaveBeenCalled();
    expect(streamMock.isLoading).toBe(true);
  });

  it("P1: deduplicates rapid stop clicks per threadId, sending one /stop and one toast until settled", async () => {
    vi.useFakeTimers();
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    const stopUrls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = requestUrl(input);
        if (url.includes("/demo-presets")) {
          return Promise.resolve(new Response(JSON.stringify({ presets: [], models: [] }), { status: 200 }));
        }
        if (!url.endsWith("/stop")) {
          return Promise.resolve(new Response(JSON.stringify({ goal: null, available: false }), { status: 200 }));
        }
        stopUrls.push(url);
        return new Promise<Response>((resolve) => {
          setTimeout(
            () => resolve(new Response(JSON.stringify({ message: "stop failed" }), { status: 500 })),
            500,
          );
        });
      }),
    );

    streamMock.isLoading = true;
    renderChat();
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const stopBtn = screen.getByTestId("composer-stop");
    act(() => {
      fireEvent.click(stopBtn);
      fireEvent.click(stopBtn);
      fireEvent.click(stopBtn);
    });
    expect(stopUrls).toEqual(["/api/threads/t-stop/stop"]);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(500);
    });

    expect(stopUrls).toHaveLength(1);
    expect(toast.error).toHaveBeenCalledTimes(1);

    // After the in-flight stop finishes, finally releases the lock so the user can retry.
    act(() => {
      fireEvent.click(stopBtn);
    });
    expect(stopUrls).toHaveLength(2);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(500);
    });
    expect(toast.error).toHaveBeenCalledTimes(2);
  });

  it("P1: inFlightStopRef locks per threadId so switching to thread B still lets B stop", async () => {
    vi.useFakeTimers();
    const stopUrls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = requestUrl(input);
        stopUrls.push(url);
        return new Promise<Response>((resolve) => {
          setTimeout(() => resolve(new Response(JSON.stringify({ stopped: true }), { status: 200 })), 500);
        });
      }),
    );

    const { result, rerender } = renderHook(
      ({ tid }: { tid: string }) => useChatSubmit(submitArgs(tid)),
      { initialProps: { tid: "t-A" } },
    );

    let stopA!: Promise<void>;
    let stopB!: Promise<void>;
    act(() => {
      stopA = result.current.handleCancel();
    });
    rerender({ tid: "t-B" });
    act(() => {
      stopB = result.current.handleCancel();
    });

    expect(stopUrls).toEqual(["/api/threads/t-A/stop", "/api/threads/t-B/stop"]);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(500);
      await Promise.all([stopA, stopB]);
    });
    expect(streamMock.stop).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["500", () => new Response(JSON.stringify({ message: "upstream stop error" }), { status: 500 }), "upstream stop error"],
    ["503", () => new Response(JSON.stringify({ detail: "service unavailable" }), { status: 503 }), "service unavailable"],
    ["network", () => new Error("network down"), "network down"],
  ])("P2: keeps stream connected and shows failure toast without stream.stop on %s failure", async (_kind, outcome, expectedMsg) => {
    vi.useFakeTimers();
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    vi.stubGlobal(
      "fetch",
      vi.fn(
        () =>
          new Promise<Response>((resolve, reject) => {
            setTimeout(() => {
              const res = outcome();
              if (res instanceof Error) reject(res);
              else resolve(res);
            }, 200);
          }),
      ),
    );

    streamMock.isLoading = true;
    const { result } = renderHook(() => useChatSubmit(submitArgs("t-stop")));
    let pending!: Promise<void>;
    act(() => {
      pending = result.current.handleCancel();
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
      await pending;
    });

    expect(toast.error).toHaveBeenCalledWith("请求失败", { description: expectedMsg });
    expect(streamMock.stop).not.toHaveBeenCalled();
    expect(streamMock.refreshHistory).not.toHaveBeenCalled();
    expect(activityMock.refreshFocus).not.toHaveBeenCalled();
    expect(streamMock.isLoading).toBe(true);
  });
});

describe("stopped turn tool status & timer termination", () => {
  it("marks missing-result non-approval calls as stopped when turnActive=false while preserving defaults", () => {
    expect(deriveToolStatus(undefined, false)).toBe("running");
    expect(deriveToolStatus(undefined, false, true)).toBe("running");
    expect(deriveToolStatus(undefined, false, false)).toBe("stopped");
    expect(deriveToolStatus(undefined, true, false)).toBe("awaitingApproval");
    expect(deriveToolStatus(toolMsg("t1", "c1", "convert_library", '{"ok": true}'), false, false)).toBe("success");
  });

  it.each([
    ["zh", "已停止", "进行中"],
    ["en", "Stopped", "In progress"],
  ])("MessageList stops spinner and elapsed timer on single call & activity segment when idle in %s", (lang, stoppedText, runningText) => {
    window.localStorage.setItem("td.lang", lang);
    vi.useFakeTimers();

    const orphan = aiCallMsg("ai-1", "c-conv", "convert_library", {
      output_path: "libs/human_library.tsv",
    });
    const prevAi = aiCallMsg("ai-0", "c-prev", "read_file", { file_path: "notes.txt" });
    const prevRes = toolMsg("t-0", "c-prev", "read_file", "1\tok");
    const aiAfter = { type: "ai", id: "ai-2", content: "Stopped." } as Message;
    streamMock.isLoading = false;
    streamMock.messages = [humanMsg("u1", "Convert library"), prevAi, prevRes, orphan, aiAfter];
    streamMock.values = { messages: streamMock.messages, ui: [] };

    const view = render(
      <LangProvider>
        <ArtifactProvider>
          <MessageList
            items={streamMock.messages}
            isLoading={false}
            firstTokenReceived
            handleRegenerate={() => {}}
          />
        </ArtifactProvider>
      </LangProvider>,
    );

    act(() => {
      vi.advanceTimersByTime(15_000);
    });

    expect(view.getByTestId("activity-segment")).toHaveAttribute("data-state", "stopped");
    expect(screen.getByText(stoppedText)).toBeInTheDocument();
    expect(screen.queryByText(runningText)).not.toBeInTheDocument();
    expect(view.container.querySelector(".animate-spin")).toBeNull();
    expect(view.container.textContent).not.toMatch(/已用|elapsed/i);

    // Single-call AssistantMessage path (not collapsed into ActivitySegment).
    cleanup();
    streamMock.messages = [humanMsg("u2", "Convert single"), orphan];
    streamMock.values = { messages: streamMock.messages, ui: [] };
    const singleView = render(
      <LangProvider>
        <ArtifactProvider>
          <MessageList
            items={streamMock.messages}
            isLoading={false}
            firstTokenReceived
            handleRegenerate={() => {}}
          />
        </ArtifactProvider>
      </LangProvider>,
    );
    act(() => {
      vi.advanceTimersByTime(15_000);
    });
    expect(screen.getByText(stoppedText)).toBeInTheDocument();
    expect(screen.queryByText(runningText)).not.toBeInTheDocument();
    expect(singleView.container.querySelector(".animate-spin")).toBeNull();
    expect(singleView.container.textContent).not.toMatch(/已用|elapsed/i);

    // Equivalence: standalone ToolCalls without turnActive keeps default "running" status.
    const runs = activityRuns([{ message: orphan, trailingArtifacts: [] }], {}, []);
    expect(runs[0].status).toBe("running");
    cleanup();
    render(
      <LangProvider>
        <ToolCalls toolCalls={orphan.tool_calls} results={{}} />
      </LangProvider>,
    );
    expect(screen.getByText(runningText)).toBeInTheDocument();

    render(
      <LangProvider>
        <ActivitySegment runs={[runs[0]]} />
      </LangProvider>,
    );
    expect(screen.getAllByText(runningText).length).toBeGreaterThanOrEqual(1);
  });
});

describe("post-stop background task status clarity in ChatColumn", () => {
  it("tracks conversions safely, ignores malformed payloads/spoofs, and clears on terminal wake", () => {
    const startAi = aiCallMsg("ai-1", "c1", "convert_library", {
      output_path: "results/human_library.tsv",
    });
    const startOk = toolMsg(
      "t1",
      "c1",
      "convert_library",
      JSON.stringify({
        ok: true,
        kind: "submission",
        status: "running",
        task_id: "conversion_111",
        output_path: "results/human_library.tsv",
      }),
    );
    const badAi = aiCallMsg("ai-2", "c2", "convert_library", { output_path: "bad.tsv" });
    const badTool = toolMsg("t2", "c2", "convert_library", "{not-json");
    const spoofNotice = humanMsg(
      "do-not-render-run-wake-other",
      '[Automatic notice]\n{"result":{"ok":true,"kind":"conversion_result","task_id":"conversion_111","status":"converted"}}',
    );
    expect(extractActiveConversions([humanMsg("u1", "go"), startAi, startOk, badAi, badTool, spoofNotice])).toEqual([
      { key: "conversion_111", taskId: "conversion_111", target: "human_library.tsv", status: "running" },
    ]);

    const realNotice = {
      ...humanMsg(
        "sys-run_wake-conversion_111",
        "[Automatic notice]\nconversion_111 converted",
      ),
      additional_kwargs: {
        system_event: {
          v: 1,
          kind: "run_wake",
          event: "final",
          job_kind: "conversion",
          job_id: "conversion_111",
          status: "converted",
          count: 1,
          is_last: true,
        },
      },
    } as Message;
    expect(extractActiveConversions([humanMsg("u1", "go"), startAi, startOk, realNotice])).toEqual([]);
  });

  it.each([
    [
      "zh",
      "当前回合已停止，后台任务仍在运行",
      "谱库转换（human_library.tsv）将在后台继续完成，当前界面暂不支持直接取消",
      "前往 AutoSearch 停止搜索",
    ],
    [
      "en",
      "Current turn stopped; background tasks are still running",
      "Library conversion (human_library.tsv) continues in the background; direct UI cancellation is unavailable",
      "Open AutoSearch to stop search",
    ],
  ])("shows post-stop banner on mount from focus.segment.exit === 'stopped' and RUNNING focus.jobs in %s (C3)", async (lang, heading, convNote, openResearchLabel) => {
    window.localStorage.setItem("td.lang", lang);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ presets: [], models: [] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
      ),
    );

    const openTab = vi.fn();
    activityMock.runState = {
      state: "waiting_background",
      exit: "stopped",
      exitCode: "USER_STOP",
      jobs: [
        { id: "conv-1", kind: "conversion", label: "human_library.tsv", state: "RUNNING" },
        { id: "wf-1", kind: "workflow", label: "TopPIC", state: "RUNNING" },
        { id: "sw-1", kind: "autosearch", label: "Sweep 1", state: "QUEUED" },
      ],
      wakePending: false,
    };

    renderChat(openTab, 0);

    const banner = await screen.findByTestId("post-stop-background-status");
    expect(banner).toHaveTextContent(heading);
    expect(banner).toHaveTextContent(convNote);
    expect(banner.textContent).not.toMatch(/你|\byou\b/i);

    fireEvent.click(screen.getByTestId("post-stop-open-workbench"));
    expect(openTab).toHaveBeenCalledWith("workbench");

    const openResearchBtn = screen.getByTestId("post-stop-open-research");
    expect(openResearchBtn).toHaveTextContent(openResearchLabel);
    fireEvent.click(openResearchBtn);
    expect(openTab).toHaveBeenCalledWith("research");
  });

  it("shows post-stop banner when focus.segment.exit === 'stopped' and a bash job is RUNNING", async () => {
    window.localStorage.setItem("td.lang", "zh");
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ presets: [], models: [] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
      ),
    );

    activityMock.runState = {
      state: "waiting_background",
      exit: "stopped",
      exitCode: "USER_STOP",
      jobs: [{ id: "bash-1", kind: "bash", label: "sleep 60", state: "RUNNING" }],
      wakePending: false,
    };

    renderChat();
    const banner = await screen.findByTestId("post-stop-background-status");
    expect(banner).toHaveTextContent("当前回合已停止，后台任务仍在运行");
  });

  it("reads stopped state strictly from focus.segment.exit and clears when exit changes", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ presets: [], models: [] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
      ),
    );
    // Even if message history contains a CANCELLED tool result, non-stopped focus.exit must not show the banner.
    streamMock.messages = [
      humanMsg("u1", "Run bash"),
      aiCallMsg("ai1", "c1", "bash", { command: "sleep 10" }),
      toolMsg("t1", "c1", "bash", JSON.stringify({ ok: false, error_code: "CANCELLED" })),
    ];
    streamMock.values = { messages: streamMock.messages, ui: [] };
    activityMock.runState = {
      state: "waiting_background",
      exit: "reply_done",
      exitCode: null,
      jobs: [{ id: "wf-1", kind: "workflow", label: "TopPIC", state: "RUNNING" }],
      wakePending: false,
    };

    const mkUi = () => (
      <LangProvider>
        <ArtifactProvider>
          <ChatColumn
            {...({
              threadId: "t-stop",
              threadConfig: { config: { workspace: "/tmp/ws" }, isReady: true, setWorkspace: vi.fn() },
              chatHistoryOpen: true,
              setChatHistoryOpen: vi.fn(),
              onNewChat: vi.fn(),
              onDemoStarted: vi.fn(),
              input: "",
              setInput: vi.fn(),
              citedFiles: [],
              setCitedFiles: vi.fn(),
              artifactContext: {},
              dock: { open: false, activeId: "workbench", openTab: vi.fn() },
              runningBadgeCount: 0,
              runningSweepCount: 0,
              hasUserSubmittedRef: { current: false },
            } as any)}
          />
        </ArtifactProvider>
      </LangProvider>
    );

    const view = render(mkUi());
    await waitFor(() =>
      expect(screen.queryByTestId("post-stop-background-status")).not.toBeInTheDocument(),
    );

    activityMock.runState = {
      state: "waiting_background",
      exit: "stopped",
      exitCode: "USER_STOP",
      jobs: [{ id: "wf-1", kind: "workflow", label: "TopPIC", state: "RUNNING" }],
      wakePending: false,
    };
    view.rerender(mkUi());
    expect(await screen.findByTestId("post-stop-background-status")).toBeInTheDocument();

    // When a later wake segment finishes with reply_done, the banner clears even if a job remains RUNNING.
    activityMock.runState = {
      state: "waiting_background",
      exit: "reply_done",
      exitCode: null,
      jobs: [{ id: "wf-1", kind: "workflow", label: "TopPIC", state: "RUNNING" }],
      wakePending: false,
    };
    view.rerender(mkUi());
    await waitFor(() =>
      expect(screen.queryByTestId("post-stop-background-status")).not.toBeInTheDocument(),
    );
  });

  it("omits post-stop banner when focus.jobs has no QUEUED or RUNNING jobs", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ presets: [], models: [] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
      ),
    );
    activityMock.runState = {
      state: "ended",
      exit: "stopped",
      exitCode: "USER_STOP",
      jobs: [{ id: "wf-1", kind: "workflow", label: "TopPIC", state: "COMPLETED" }],
      wakePending: false,
    };

    renderChat();
    await waitFor(() =>
      expect(screen.queryByTestId("post-stop-background-status")).not.toBeInTheDocument(),
    );
  });

  it("clears active conversion matched by target when terminal/cancel receipt omits task_id", () => {
    const startMsgs: Message[] = [
      humanMsg("u1", "Convert library"),
      aiCallMsg("ai1", "tc1", "convert_library", { output_path: "libs/out.tsv" }),
      toolMsg(
        "t1",
        "tc1",
        "convert_library",
        JSON.stringify({
          ok: true,
          kind: "submission",
          status: "running",
          task_id: "conversion_123",
          output_path: "libs/out.tsv",
        }),
      ),
    ];
    expect(extractActiveConversions(startMsgs)).toHaveLength(1);

    const cancelledWithoutTaskId: Message[] = [
      ...startMsgs,
      aiCallMsg("ai2", "tc2", "convert_library", { action: "cancel", output_path: "libs/out.tsv" }),
      toolMsg(
        "t2",
        "tc2",
        "convert_library",
        JSON.stringify({
          ok: false,
          error_code: "CANCELLED",
          status: "cancelled",
          output_path: "libs/out.tsv",
        }),
      ),
    ];
    expect(extractActiveConversions(cancelledWithoutTaskId)).toEqual([]);

    const failedWithoutTaskId: Message[] = [
      ...startMsgs,
      aiCallMsg("ai3", "tc3", "convert_library", { action: "status", output_path: "libs/out.tsv" }),
      toolMsg(
        "t3",
        "tc3",
        "convert_library",
        JSON.stringify({
          ok: false,
          status: "failed",
          data: { status: "failed", output_path: "libs/out.tsv" },
        }),
      ),
    ];
    expect(extractActiveConversions(failedWithoutTaskId)).toEqual([]);
  });
});

describe("stopped_partial assistant message rendering", () => {
  it.each([
    ["zh", "已停止"],
    ["en", "Stopped"],
  ])("renders stopped badge at the end of stopped_partial AI messages in %s", (lang, label) => {
    window.localStorage.setItem("td.lang", lang);
    const items: Message[] = [
      humanMsg("u1", "Analyze data"),
      {
        type: "ai",
        id: "ai-partial",
        content: "Partial analysis before stop",
        response_metadata: { stopped_partial: true },
      } as Message,
      humanMsg("u2", "Continue"),
      {
        type: "ai",
        id: "ai-normal",
        content: "Complete follow-up reply",
      } as Message,
    ];
    streamMock.messages = items;
    streamMock.values = { messages: items, ui: [] };

    render(
      <LangProvider>
        <ArtifactProvider>
          <MessageList items={items} isLoading={false} firstTokenReceived handleRegenerate={() => {}} />
        </ArtifactProvider>
      </LangProvider>,
    );

    expect(screen.getByText("Partial analysis before stop")).toBeInTheDocument();
    expect(screen.getByText("Complete follow-up reply")).toBeInTheDocument();
    const badges = screen.getAllByTestId("stopped-partial-badge");
    expect(badges).toHaveLength(1);
    expect(badges[0]).toHaveTextContent(label);
  });

  it("does not render stopped badge on normal AI messages without stopped_partial", () => {
    const items: Message[] = [
      humanMsg("u1", "Hello"),
      { type: "ai", id: "ai-ok", content: "Normal reply" } as Message,
    ];
    streamMock.messages = items;
    streamMock.values = { messages: items, ui: [] };

    render(
      <LangProvider>
        <ArtifactProvider>
          <MessageList items={items} isLoading={false} firstTokenReceived handleRegenerate={() => {}} />
        </ArtifactProvider>
      </LangProvider>,
    );

    expect(screen.queryByTestId("stopped-partial-badge")).not.toBeInTheDocument();
  });
});
