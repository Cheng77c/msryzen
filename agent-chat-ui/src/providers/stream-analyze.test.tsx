import { act, render } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import type { ThreadDigest } from "@/lib/thread-digest";
import { StreamProvider, useStreamContext } from "./Stream";

const sdk = vi.hoisted(() => ({
  interrupt: undefined as unknown,
  isLoading: false,
  values: { approval_mode: "auto" as const, messages: [] as unknown[] },
  messages: [] as unknown[],
  digest: null as ThreadDigest | null,
  submit: vi.fn(),
}));

vi.mock("@langchain/langgraph-sdk/react", () => ({
  useStream: () => ({
    values: sdk.values,
    messages: sdk.messages,
    interrupt: sdk.interrupt,
    isLoading: sdk.isLoading,
    submit: sdk.submit,
    stop: vi.fn(),
    joinStream: vi.fn(),
    client: {
      threads: {
        updateState: vi.fn(async () => ({ configurable: {} })),
        getState: vi.fn(async () => ({ checkpoint: {} })),
        get: vi.fn(async () => ({ metadata: {} })),
      },
      runs: { list: vi.fn(async () => []) },
    },
  }),
}));

vi.mock("@langchain/langgraph-sdk", () => ({
  Client: class {
    threads = {
      updateState: vi.fn(async () => ({ configurable: {} })),
      getState: vi.fn(async () => ({ checkpoint: {} })),
      get: vi.fn(async () => ({ metadata: {} })),
      getHistory: vi.fn(async () => []),
    };
    runs = { list: vi.fn(async () => []) };
  },
}));

vi.mock("@/hooks/useLiteThreadState", () => ({ useLiteThreadState: () => undefined }));
vi.mock("@/hooks/useServerHistory", () => ({ useServerHistory: () => ({ data: [] }) }));
vi.mock("@/hooks/useStoppedHistory", () => ({
  useStoppedHistory: () => ({ onStop: vi.fn(), refreshHistory: vi.fn(), clearStopped: vi.fn() }),
}));
vi.mock("@/hooks/useThreadDigest", () => ({
  useThreadDigest: () => ({ digest: sdk.digest, loading: false, refresh: vi.fn() }),
}));
vi.mock("./Thread", () => ({ useThreads: () => ({ surfaceThread: vi.fn() }) }));
vi.mock("@/lib/engine-ready", () => ({
  useEngineReady: () => ({ engine: "ready", viewerReady: true }),
}));
vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }));

let ctx: ReturnType<typeof useStreamContext>;
function Probe() {
  ctx = useStreamContext();
  return null;
}

function mountProvider(threadId = "t-analyze") {
  return render(
    <LangProvider>
      <NuqsTestingAdapter searchParams={`?threadId=${threadId}`}>
        <StreamProvider>
          <Probe />
        </StreamProvider>
      </NuqsTestingAdapter>
    </LangProvider>,
  );
}

describe("StreamProvider analyzeJob platform_action and digest-derived analyzedNodeIds", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.setItem("td.lang", "zh");
    window.sessionStorage.clear();
    sdk.values = { approval_mode: "auto", messages: [] };
    sdk.messages = [];
    sdk.digest = null;
    vi.stubEnv("NEXT_PUBLIC_API_URL", "http://backend");
    vi.stubEnv("NEXT_PUBLIC_ASSISTANT_ID", "topdown_agent");
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    window.localStorage.clear();
    window.sessionStorage.clear();
  });

  it("emits platform_action, display_text, and origin=user_action without touching sessionStorage", async () => {
    window.sessionStorage.setItem("analyzedNodeIds", JSON.stringify(["stale-session-node"]));
    const setSpy = vi.spyOn(Storage.prototype, "setItem");

    sdk.digest = {
      tip: "tip-1",
      total: 2,
      last_message_id: "m-2",
      title: "test",
      title_by: null,
      job_submissions: [],
      artifacts: [],
      analyzed_nodes: ["digest-node-1"],
      token: { latest: null, recent: [], totals: { input: 0, cached: 0, output: 0 }, calls: 0 },
      registrations: 0,
      has_terminal: false,
      has_plan_result: false,
    };
    sdk.values.messages = [
      {
        type: "human",
        id: "live-pa",
        content: "[User action] Analyze button on node live-node-2 (toppic, COMPLETED).",
        additional_kwargs: {
          platform_action: {
            kind: "analyze_node",
            node_id: "live-node-2",
            tool: "toppic",
            status: "COMPLETED",
          },
          display_text: "分析节点结果",
          origin: "user_action",
        },
      },
    ];

    mountProvider();

    expect(ctx.analyzedNodeIds.has("digest-node-1")).toBe(true);
    expect(ctx.analyzedNodeIds.has("live-node-2")).toBe(true);
    expect(ctx.analyzedNodeIds.has("stale-session-node")).toBe(false);

    await act(async () => {
      ctx.analyzeJob("node-42", "toppic");
    });

    expect(sdk.submit).toHaveBeenCalledTimes(1);
    const submitted = sdk.submit.mock.calls[0][0] as {
      messages: Array<{ type: string; content: string; additional_kwargs?: Record<string, unknown> }>;
    };
    expect(submitted.messages).toHaveLength(1);
    expect(submitted.messages[0]).toMatchObject({
      type: "human",
      content: "[User action] Analyze button on node node-42 (toppic, COMPLETED). Analyze this node's results.",
      additional_kwargs: {
        platform_action: {
          kind: "analyze_node",
          node_id: "node-42",
          tool: "toppic",
          status: "COMPLETED",
        },
        display_text: "分析节点结果",
        origin: "user_action",
      },
    });
    expect(setSpy).not.toHaveBeenCalledWith("analyzedNodeIds", expect.anything());
  });
});
