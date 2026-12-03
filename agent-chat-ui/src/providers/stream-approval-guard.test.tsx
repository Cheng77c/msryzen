import { act, render } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { StreamProvider, useStreamContext } from "./Stream";

const sdk = vi.hoisted(() => ({
  interrupt: { value: { type: "params_review", approval_id: "ap-1" } } as unknown,
  isLoading: false,
  values: { approval_mode: "interactive" as const, messages: [] as unknown[] },
  messages: [] as unknown[],
  updateState: vi.fn(async () => ({ configurable: { checkpoint_id: "cp-broken" } })),
  getState: vi.fn(async () => ({ checkpoint: { checkpoint_id: "cp-broken" } })),
  submit: vi.fn(),
  runsList: vi.fn(async () => []),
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
      threads: { updateState: sdk.updateState, getState: sdk.getState, get: vi.fn(async () => ({ metadata: {} })) },
      runs: { list: sdk.runsList },
    },
  }),
}));

vi.mock("@langchain/langgraph-sdk", () => ({
  Client: class {
    threads = { updateState: sdk.updateState, getState: sdk.getState, get: vi.fn(async () => ({ metadata: {} })), getHistory: vi.fn(async () => []) };
    runs = { list: sdk.runsList };
  },
}));

vi.mock("@/hooks/useLiteThreadState", () => ({ useLiteThreadState: () => undefined }));
vi.mock("@/hooks/useServerHistory", () => ({ useServerHistory: () => ({ data: [] }) }));
vi.mock("@/hooks/useStoppedHistory", () => ({
  useStoppedHistory: () => ({ onStop: vi.fn(), refreshHistory: vi.fn(), clearStopped: vi.fn() }),
}));
vi.mock("@/hooks/useThreadDigest", () => ({
  useThreadDigest: () => ({ digest: null, refresh: vi.fn() }),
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

describe("StreamProvider setApprovalMode 等待批准中断保护 (P1-3)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.setItem("td.lang", "zh");
    sdk.interrupt = { value: { type: "params_review", approval_id: "ap-1" } };
    sdk.values = { approval_mode: "interactive", messages: [] };
    vi.stubEnv("NEXT_PUBLIC_API_URL", "http://backend");
    vi.stubEnv("NEXT_PUBLIC_ASSISTANT_ID", "topdown_agent");
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    window.localStorage.clear();
  });

  it("存在活跃批准中断时调用 setApprovalMode 不会写 updateState 破坏中断，卡片仍可正常提交 resume", async () => {
    render(
      <LangProvider>
        <NuqsTestingAdapter searchParams="?threadId=t-appr">
          <StreamProvider>
            <Probe />
          </StreamProvider>
        </NuqsTestingAdapter>
      </LangProvider>,
    );

    await act(async () => {
      await ctx.setApprovalMode("auto");
    });

    expect(sdk.updateState).not.toHaveBeenCalled();
    expect(ctx.persistedApprovalMode).toBe("interactive");
    expect(ctx.optimisticApprovalMode).toBeNull();

    const { toast } = await import("sonner");
    expect(toast.error).toHaveBeenCalledWith("有待确认的批准请求，请先批准或拒绝");

    await act(async () => {
      await ctx.submit(undefined, { command: { resume: { approved: true, approval_id: "ap-1" } } } as any);
    });
    expect(sdk.submit).toHaveBeenCalledTimes(1);
    const submitOpts = sdk.submit.mock.calls[0][1] as { command?: { resume?: unknown }; checkpoint?: unknown };
    expect(submitOpts.checkpoint).toBeUndefined();
    expect(submitOpts.command).toEqual({ resume: { approved: true, approval_id: "ap-1" } });
  });

  it("无中断时切换审批方式正常调用 updateState", async () => {
    sdk.interrupt = undefined;
    sdk.isLoading = false;
    render(
      <LangProvider>
        <NuqsTestingAdapter searchParams="?threadId=t-free">
          <StreamProvider>
            <Probe />
          </StreamProvider>
        </NuqsTestingAdapter>
      </LangProvider>,
    );

    await act(async () => {
      await ctx.setApprovalMode("auto");
    });

    expect(sdk.updateState).toHaveBeenCalledWith("t-free", { values: { approval_mode: "auto" } });
  });

  it("本轮运行中（isLoading=true）调用 setApprovalMode 不写 updateState 并弹出同风格错误提示", async () => {
    sdk.interrupt = undefined;
    sdk.isLoading = true;
    render(
      <LangProvider>
        <NuqsTestingAdapter searchParams="?threadId=t-busy">
          <StreamProvider>
            <Probe />
          </StreamProvider>
        </NuqsTestingAdapter>
      </LangProvider>,
    );

    await act(async () => {
      await ctx.setApprovalMode("auto");
    });

    expect(sdk.updateState).not.toHaveBeenCalled();
    const { toast } = await import("sonner");
    expect(toast.error).toHaveBeenCalledWith("运行中，请等待本轮结束");
    sdk.isLoading = false;
  });
});
