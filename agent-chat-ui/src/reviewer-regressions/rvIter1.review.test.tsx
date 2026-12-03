import { act, renderHook, waitFor } from "@testing-library/react";
import { Client } from "@langchain/langgraph-sdk";
import { useStream } from "@langchain/langgraph-sdk/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { toast } from "sonner";
import { useServerHistory } from "@/hooks/useServerHistory";
import { useStoppedHistory } from "@/hooks/useStoppedHistory";
import { useChatSubmit } from "@/components/thread/chat/useChatSubmit";
import { useMessageWindow } from "@/components/thread/shell/useMessageWindow";

const holder = vi.hoisted(() => ({ current: null as any }));
vi.mock("@/providers/Stream", () => ({
  useStreamContext: () => holder.current,
}));
vi.mock("@/providers/Thread", () => ({
  useThreads: () => ({ surfaceThread: vi.fn() }),
}));
vi.mock("@/i18n", () => ({ useT: () => (key: string) => key }));
vi.mock("sonner", () => ({ toast: { error: vi.fn() } }));

type Msg = { id: string; type: "human" | "ai"; content: string };
const messages: Msg[] = [
  { id: "human-1", type: "human", content: "start" },
  { id: "ai-1", type: "ai", content: "running" },
  { id: "ai-2", type: "ai", content: "saved after last event" },
];
const approval = {
  id: "interrupt-1",
  value: { approval_id: "approval-1", action: "run_workflow" },
};
const checkpoint = (id: string, list: Msg[], interrupts: any[] = []) => ({
  values: { messages: list },
  next: [],
  tasks: interrupts.length ? [{ id: "task-1", interrupts }] : [],
  checkpoint: { thread_id: "thread-1", checkpoint_ns: "", checkpoint_id: id },
  metadata: {},
  created_at: "2026-11-11T00:00:00Z",
  parent_checkpoint: null,
});
const ids = (list: Msg[]) => list.map((m) => m.id);
function client() {
  return new Client({ apiUrl: "http://127.0.0.1:1" });
}
function args() {
  return {
    threadId: "thread-1",
    workspaceReady: true,
    workspace: "/project",
    input: "",
    setInput: vi.fn(),
    contentBlocks: [],
    setContentBlocks: vi.fn(),
    msFiles: [],
    setMsFiles: vi.fn(),
    hiddenContext: null,
    setHiddenContext: vi.fn(),
    artifactContext: {},
    resolvedApprovalMode: "interactive" as const,
    hasUserSubmittedRef: { current: false },
  };
}
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function requestUrl(input: RequestInfo | URL): string {
  if (typeof input === "string") return input;
  return input instanceof URL ? input.href : input.url;
}

async function approvalScenario(
  extraSavedMessage: boolean,
  lite = false,
  staleInterrupt = false,
) {
  const c = client();
  let stored = [checkpoint("c1", [messages[0]], [approval])];
  const stopRequests: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = requestUrl(input);
      if (url.endsWith("/threads/thread-1/stop") && init?.method === "POST") {
        stopRequests.push(url);
        stored = [
          checkpoint("c2", extraSavedMessage ? messages : messages.slice(0, 2)),
        ];
        return new Response(JSON.stringify({ thread_id: "thread-1", stopped: true }), { status: 200 });
      }
      return new Response(
        JSON.stringify({
          messages: messages.slice(0, 2),
          next_before: null,
          has_more: false,
          total: 2,
        }),
        { status: 200 },
      );
    }),
  );
  const getHistory = vi
    .spyOn(c.threads, "getHistory")
    .mockImplementation(async () => stored as any);
  const list = vi
    .spyOn(c.runs, "list")
    .mockResolvedValue([{ run_id: "run-1", status: "running" }] as any);
  const cancel = vi.spyOn(c.runs, "cancel").mockResolvedValue(undefined as any);
  const run = vi.spyOn(c.runs, "stream").mockImplementation(((
    _id: string,
    _assistant: string,
    opts: any,
  ) => {
    return (async function* () {
      const visible = messages.slice(0, 2);
      yield { event: "values", data: { messages: visible } };
      if (staleInterrupt)
        yield { event: "values", data: { __interrupt__: [approval] } };
      await new Promise<void>((resolve) => {
        if (opts.signal.aborted) resolve();
        else
          opts.signal.addEventListener("abort", () => resolve(), {
            once: true,
          });
      });
      yield {
        event: "error",
        data: { error: "UserInterrupt", message: "paused" },
      };
    })() as any;
  }) as any);
  vi.spyOn(console, "error").mockImplementation(() => {});
  const readFullHistory = vi.fn(async () => stored as any);
  const h = renderHook(() => {
    const history = useServerHistory<any>(c, "thread-1", 10);
    const shortHistory = {
      ...history,
      mutate: async () => {
        const states = await history.mutate();
        return states?.map((state) => ({
          ...state,
          values: {
            ...state.values,
            messages: state.values.messages.slice(-2),
          },
        }));
      },
    };
    const selectedHistory = lite ? shortHistory : history;
    const { onStop, refreshHistory } = useStoppedHistory(
      selectedHistory,
      "thread-1",
      c,
      lite ? readFullHistory : undefined,
    );
    const stream = useStream<any>({
      client: c,
      assistantId: "agent",
      threadId: "thread-1",
      fetchStateHistory: { limit: 10 },
      thread: selectedHistory,
      onStop,
    });
    holder.current = { ...stream, refreshHistory };
    const submit = useChatSubmit(args() as any);
    const window = useMessageWindow("thread-1");
    return { history, stream, window, ...submit };
  });
  await waitFor(() =>
    expect(
      (
        h.result.current.stream.interrupt?.value as
          | { approval_id?: string }
          | undefined
      )?.approval_id,
    ).toBe("approval-1"),
  );
  expect(ids(h.result.current.stream.messages as Msg[])).toEqual(["human-1"]);
  act(() => {
    void h.result.current.stream.submit(
      {},
      { command: { resume: { approved: false, approval_id: "approval-1" } } },
    );
  });
  await waitFor(() => expect(h.result.current.stream.isLoading).toBe(true));
  await waitFor(() =>
    expect(h.result.current.stream.messages.length).toBeGreaterThanOrEqual(2),
  );
  expect(run.mock.calls[0][2]).toMatchObject({
    command: { resume: { approved: false, approval_id: "approval-1" } },
  });
  await act(async () => {
    await h.result.current.handleCancel();
  });
  await waitFor(() => expect(h.result.current.stream.isLoading).toBe(false));
  expect(stopRequests).toHaveLength(1);
  expect(list).not.toHaveBeenCalled();
  expect(cancel).not.toHaveBeenCalled();
  expect(getHistory).toHaveBeenCalledTimes(2);
  expect(h.result.current.history.data?.[0].checkpoint.checkpoint_id).toBe(
    "c2",
  );
  expect(h.result.current.stream.interrupt).toBeUndefined();
  expect(ids(h.result.current.stream.messages as Msg[])).toEqual(
    ids(stored[0].values.messages),
  );
  expect(ids(h.result.current.window.items as Msg[])).toEqual(
    ids(stored[0].values.messages),
  );
  if (lite) expect(readFullHistory).toHaveBeenCalledTimes(1);
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((ok, fail) => {
    resolve = ok;
    reject = fail;
  });
  return { promise, resolve, reject };
}

describe("rvIter1 review: simulated service and SDK", () => {
  it("暂停时服务端有未送达的已保存消息：界面显示服务端完整状态", async () => {
    await approvalScenario(true);
  });
  it("瘦状态模式暂停后仍使用服务端完整 head", async () => {
    await approvalScenario(true, true);
  });
  it("暂停后清除旧流值里已经处理的审批", async () => {
    await approvalScenario(true, false, true);
  });
  it("切换线程后旧请求晚到：当前线程仍保持已加载消息", async () => {
    const c = client();
    const a = deferred<any[]>(),
      b = deferred<any[]>();
    vi.spyOn(c.threads, "getHistory").mockImplementation(
      (id: string) => (id === "A" ? a.promise : b.promise) as any,
    );
    const h = renderHook(
      ({ id }) => {
        const history = useServerHistory<any>(c, id, 10);
        const stream = useStream<any>({
          client: c,
          assistantId: "agent",
          threadId: id,
          fetchStateHistory: { limit: 10 },
          thread: history,
        });
        return { history, stream };
      },
      { initialProps: { id: "A" } },
    );
    h.rerender({ id: "B" });
    await act(async () => {
      b.resolve([checkpoint("b", [messages[1]])]);
      await b.promise;
    });
    await waitFor(() =>
      expect(ids(h.result.current.stream.messages as Msg[])).toEqual(["ai-1"]),
    );
    await act(async () => {
      a.resolve([checkpoint("a", [messages[0]])]);
      await a.promise;
    });
    expect(h.result.current.stream.isThreadLoading).toBe(false);
    expect(ids(h.result.current.stream.messages as Msg[])).toEqual(["ai-1"]);
    await sdkBaseline();
  });
  async function sdkBaseline() {
    const c = client();
    const a = deferred<any[]>(),
      b = deferred<any[]>();
    vi.spyOn(c.threads, "getHistory").mockImplementation(
      (id: string) => (id === "A" ? a.promise : b.promise) as any,
    );
    const h = renderHook(
      ({ id }) =>
        useStream<any>({
          client: c,
          assistantId: "agent",
          threadId: id,
          fetchStateHistory: { limit: 10 },
        }),
      { initialProps: { id: "A" } },
    );
    h.rerender({ id: "B" });
    await act(async () => {
      b.resolve([checkpoint("b", [messages[1]])]);
      await b.promise;
    });
    await waitFor(() =>
      expect(ids(h.result.current.messages as Msg[])).toEqual(["ai-1"]),
    );
    await act(async () => {
      a.resolve([checkpoint("a", [messages[0]])]);
      await a.promise;
    });
    expect(h.result.current.isThreadLoading).toBe(false);
    expect(ids(h.result.current.messages as Msg[])).toEqual(["ai-1"]);
  }
  it("刷新失败时保留已加载消息并可再次刷新", async () => {
    const c = client();
    const get = vi.spyOn(c.threads, "getHistory");
    get
      .mockResolvedValueOnce([checkpoint("c1", [messages[0]])] as any)
      .mockRejectedValueOnce(new Error("temporary service error"))
      .mockResolvedValueOnce([checkpoint("c2", messages.slice(0, 2))] as any);
    const h = renderHook(() => useServerHistory<any>(c, "thread-1", 10));
    await waitFor(() => expect(h.result.current.data?.length).toBe(1));
    await act(async () => {
      await h.result.current.mutate();
    });
    expect(h.result.current.error).toBeTruthy();
    expect(h.result.current.data?.[0].values.messages).toEqual([messages[0]]);
    await act(async () => {
      await h.result.current.mutate();
    });
    expect(h.result.current.data?.[0].values.messages).toEqual(
      messages.slice(0, 2),
    );
  });
});

it("同线程倒序刷新及后续刷新失败时，保留较新结果", async () => {
  const c = client();
  const old = deferred<any[]>(),
    fresh = deferred<any[]>();
  vi.spyOn(c.threads, "getHistory")
    .mockResolvedValueOnce([checkpoint("initial", [messages[0]])] as any)
    .mockImplementationOnce(() => old.promise as any)
    .mockImplementationOnce(() => fresh.promise as any)
    .mockRejectedValueOnce(new Error("temporary"));
  const h = renderHook(() => useServerHistory<any>(c, "thread-1", 10));
  await waitFor(() =>
    expect(h.result.current.data?.[0].checkpoint.checkpoint_id).toBe("initial"),
  );
  act(() => {
    void h.result.current.mutate();
    void h.result.current.mutate();
  });
  await act(async () => {
    fresh.resolve([checkpoint("fresh", messages)]);
    await fresh.promise;
  });
  await act(async () => {
    old.resolve([checkpoint("old", [messages[0]])]);
    await old.promise;
  });
  expect(h.result.current.data?.[0].checkpoint.checkpoint_id).toBe("fresh");
  await act(async () => {
    await h.result.current.mutate();
  });
  expect(h.result.current.error).toBeTruthy();
  expect(h.result.current.data?.[0].checkpoint.checkpoint_id).toBe("fresh");
});

it("切换后端时同名线程不沿用旧后端的历史", async () => {
  const first = client(),
    second = client();
  const fresh = deferred<any[]>();
  vi.spyOn(first.threads, "getHistory").mockResolvedValue([
    checkpoint("first-backend", [messages[0]]),
  ] as any);
  vi.spyOn(second.threads, "getHistory").mockImplementation(
    () => fresh.promise as any,
  );
  const h = renderHook(
    ({ current }) => useServerHistory<any>(current, "thread-1", 10),
    { initialProps: { current: first } },
  );
  await waitFor(() =>
    expect(h.result.current.data?.[0].checkpoint.checkpoint_id).toBe(
      "first-backend",
    ),
  );
  h.rerender({ current: second });
  expect(h.result.current.data).toBeUndefined();
  await act(async () => {
    fresh.resolve([checkpoint("second-backend", [messages[1]])]);
    await fresh.promise;
  });
  expect(h.result.current.data?.[0].checkpoint.checkpoint_id).toBe(
    "second-backend",
  );
});

it("暂停后重读完整 head 失败时保留消息并报告错误", async () => {
  const currentMessages = messages.slice(0, 2);
  vi.mocked(toast.error).mockClear();
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify({ thread_id: "thread-1", stopped: true }), { status: 200 })),
  );
  holder.current = {
    messages: currentMessages,
    isLoading: false,
    stop: vi.fn(),
    client: { runs: { list: vi.fn().mockResolvedValue([]), cancel: vi.fn() } },
    refreshHistory: vi
      .fn()
      .mockRejectedValue(new Error("temporary history failure")),
  };
  const h = renderHook(() => useChatSubmit(args() as any));
  await act(async () => {
    await h.result.current.handleCancel();
  });
  expect(holder.current.messages).toEqual(currentMessages);
  expect(toast.error).toHaveBeenCalledWith(
    "stream.requestFailed",
    expect.objectContaining({ description: "temporary history failure" }),
  );
});
