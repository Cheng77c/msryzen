// The completion toast of a node with an output_dir is shown exactly once, whichever poll sees the
// terminal status first and whether or not the page was hidden when the node finished (L4 §4 item 7).
import { act, render } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { StreamProvider } from "./Stream";

const submission = {
  type: "tool",
  id: "tm-1",
  tool_call_id: "tc-1",
  content: JSON.stringify({
    kind: "submission",
    status: "RUNNING",
    job_ref: { node_id: "n1", tool: "toppic", output_dir: "/ws/out/n1" },
    data: {},
  }),
};
const sdk = vi.hoisted(() => ({ values: { messages: [] as unknown[] } }));
vi.mock("@langchain/langgraph-sdk/react", () => ({
  useStream: () => ({
    values: sdk.values,
    messages: sdk.values.messages,
    interrupt: undefined,
    isLoading: false,
    submit: vi.fn(),
    stop: vi.fn(),
    joinStream: vi.fn(),
    client: {
      threads: { updateState: vi.fn(), getState: vi.fn(async () => ({})), get: vi.fn(async () => ({ metadata: {} })) },
      runs: { list: vi.fn(async () => []) },
    },
  }),
}));
vi.mock("@langchain/langgraph-sdk", () => ({
  Client: class {
    threads = { get: vi.fn(async () => ({ metadata: {} })), getHistory: vi.fn(async () => []) };
    runs = { list: vi.fn(async () => []) };
  },
}));
vi.mock("@/hooks/useLiteThreadState", () => ({ useLiteThreadState: () => undefined }));
vi.mock("@/hooks/useServerHistory", () => ({ useServerHistory: () => ({ data: [] }) }));
vi.mock("@/hooks/useStoppedHistory", () => ({
  useStoppedHistory: () => ({ onStop: vi.fn(), refreshHistory: vi.fn(), clearStopped: vi.fn() }),
}));
vi.mock("@/hooks/useThreadDigest", () => ({ useThreadDigest: () => ({ digest: null, refresh: vi.fn() }) }));
vi.mock("./Thread", () => ({ useThreads: () => ({ surfaceThread: vi.fn() }) }));
vi.mock("@/lib/engine-ready", () => ({ useEngineReady: () => ({ engine: "ready", viewerReady: true }) }));
vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }));

const backend = { nodeStatus: "RUNNING", logDone: false, hidden: false };
const json = (body: unknown) => new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
function fakeFetch(input: RequestInfo | URL): Promise<Response> {
  const url = input instanceof Request ? input.url : String(input);
  if (url.startsWith("/api/nodes")) {
    const done = backend.nodeStatus !== "RUNNING";
    return Promise.resolve(json({ nodes: [{
      node_id: "n1", status: backend.nodeStatus, output_dir: "/ws/out/n1",
      ...(done ? { finished_at: new Date().toISOString() } : {}),
    }] }));
  }
  if (url.startsWith("/api/logs")) {
    return Promise.resolve(json(backend.logDone
      ? { lines: [], offset: 0, done: true, status: "COMPLETED" }
      : { lines: [], offset: 0, done: false }));
  }
  return Promise.resolve(json({}));
}

async function mount() {
  render(
    <LangProvider>
      <NuqsTestingAdapter searchParams="?threadId=t1">
        <StreamProvider><span /></StreamProvider>
      </NuqsTestingAdapter>
    </LangProvider>,
  );
  await act(() => vi.advanceTimersByTimeAsync(3000)); // both polls are running against a RUNNING node
}

describe("node completion toast with an output_dir", () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.clearAllMocks();
    sdk.values = { messages: [submission] };
    Object.assign(backend, { nodeStatus: "RUNNING", logDone: false, hidden: false });
    Object.defineProperty(document, "hidden", { configurable: true, get: () => backend.hidden });
    vi.stubGlobal("fetch", vi.fn(fakeFetch));
    vi.stubEnv("NEXT_PUBLIC_API_URL", "http://backend");
    vi.stubEnv("NEXT_PUBLIC_ASSISTANT_ID", "topdown_agent");
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("the node poll sees COMPLETED first: the toast is shown exactly once", async () => {
    const { toast } = await import("sonner");
    await mount();
    backend.nodeStatus = "COMPLETED";
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(toast.success).toHaveBeenCalledTimes(1);
  });

  it("the node finishes while the page is hidden: back in front, the toast is shown exactly once", async () => {
    const { toast } = await import("sonner");
    await mount();
    backend.hidden = true;
    backend.nodeStatus = "COMPLETED"; // the log answer has not caught up yet: the node poll sees the end first
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(toast.success).not.toHaveBeenCalled(); // nothing is polled while hidden
    backend.hidden = false;
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(toast.success).toHaveBeenCalledTimes(1);
  });

  it("the log poll sees done first: still exactly one toast", async () => {
    const { toast } = await import("sonner");
    await mount();
    backend.logDone = true;
    await act(() => vi.advanceTimersByTimeAsync(2_500));
    backend.nodeStatus = "COMPLETED";
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(toast.success).toHaveBeenCalledTimes(1);
  });
});
