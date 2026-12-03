// 侧栏列表的数据层：按项目分页、第一条消息后让新对话出现、项目登记。
import { act, cleanup, render } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ThreadProvider, useThreads } from "./Thread";
import { LangProvider } from "@/i18n";
import { addOwnedThread, loadOwnedThreads, OWNED_THREADS_KEY } from "@/lib/owned-threads";

const sdkSearch = vi.hoisted(() => vi.fn());
vi.mock("./client", () => ({
  createClient: () => ({
    threads: {
      search: sdkSearch,
    },
  }),
}));

type Ctx = ReturnType<typeof useThreads>;
let ctx: Ctx;
function Probe() {
  ctx = useThreads();
  return null;
}

const row = (id: string, workspace: string | null, title?: string) => ({
  thread_id: id,
  updated_at: "2026-10-02T00:00:00Z",
  workspace,
  values: { messages: title ? [{ id: `m-${id}`, type: "human", content: title }] : [] },
});

let fetchMock: ReturnType<typeof vi.fn>;
const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
const demoRes = (demo = false, presets: unknown[] = []) =>
  Promise.resolve(
    new Response(JSON.stringify({ presets }), {
      status: 200,
      headers: { "content-type": "application/json", "X-Studio-Demo": demo ? "1" : "0" },
    }),
  );
const callsFor = (prefix: string) =>
  fetchMock.mock.calls.filter(([url]) => String(url).startsWith(prefix));
const threadListCalls = () => callsFor("/api/thread-list");
const demoPresetCalls = () =>
  fetchMock.mock.calls.filter(([url]) => String(url).endsWith("/demo-presets"));

beforeEach(() => {
  sdkSearch.mockReset();
  vi.stubEnv("NEXT_PUBLIC_ASSISTANT_ID", "topdown_agent");
  vi.stubEnv("NEXT_PUBLIC_API_URL", "http://backend");
  fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
  render(
    <NuqsTestingAdapter>
      <ThreadProvider>
        <Probe />
      </ThreadProvider>
    </NuqsTestingAdapter>,
  );
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  window.localStorage.clear();
});

describe("getThreads", () => {
  it("每个项目取一页，并记下各组总数与登记的项目", async () => {
    fetchMock
      .mockReturnValueOnce(demoRes(false))
      .mockReturnValueOnce(json({ threads: [row("a", "/p", "x")], totals: { "/p": 30 }, projects: [{ path: "/e", added_at: "t" }] }));
    let got: unknown[] = [];
    await act(async () => {
      got = await ctx.getThreads();
    });
    expect(String(threadListCalls()[0][0])).toBe("/api/thread-list?assistantId=topdown_agent&limit=10");
    expect(got).toHaveLength(1);
    expect(ctx.listMeta).toEqual({ totals: { "/p": 30 }, projects: [{ path: "/e", added_at: "t" }] });
  });
});

describe("loadMoreThreads", () => {
  it("从头取到「已载入 + 一页」并整组替换（未分组 project 为空串）", async () => {
    act(() => ctx.setThreads([row("a", "/p", "x"), row("u", null, "y")] as never));
    fetchMock
      .mockReturnValueOnce(demoRes(false))
      .mockReturnValueOnce(json({ threads: [row("u", null, "y"), row("u2", null, "z")], totals: { "": 2 }, projects: [] }));
    await act(() => ctx.loadMoreThreads(null, 1));
    expect(String(threadListCalls()[0][0])).toBe("/api/thread-list?assistantId=topdown_agent&limit=11&project=");
    expect(ctx.threads.map((t) => t.thread_id).sort()).toEqual(["a", "u", "u2"]);
    expect(ctx.listMeta.totals[""]).toBe(2);
  });
});

describe("surfaceThread（第一条消息发出后）", () => {
  it("立即插入带标题、带项目的占位；后端可见且有消息后换成真实条目，然后停止重试", async () => {
    vi.useFakeTimers();
    const message = { id: "m1", type: "human" as const, content: "比对 TopPIC 结果" };
    act(() => ctx.surfaceThread("new", { message, workspace: "/p" }));
    expect(ctx.threads[0]).toMatchObject({ thread_id: "new", workspace: "/p" });
    // 第一次：线程还没有 graph_id，搜不到；第二次：搜到了但消息尚未写入；第三次：齐了
    fetchMock
      .mockReturnValueOnce(demoRes(false))
      .mockReturnValueOnce(json({ threads: [], totals: {}, projects: [] }))
      .mockReturnValueOnce(json({ threads: [row("new", "/p")], totals: { "/p": 1 }, projects: [] }))
      .mockReturnValueOnce(json({ threads: [{ ...row("new", "/p", "比对 TopPIC 结果"), status: "busy" }], totals: { "/p": 1 }, projects: [] }));
    await act(() => vi.advanceTimersByTimeAsync(250 + 500 + 500));
    expect(demoPresetCalls()).toHaveLength(1);
    expect(threadListCalls()).toHaveLength(3);
    expect(String(threadListCalls()[0][0])).toContain("project=%2Fp");
    expect(ctx.threads).toHaveLength(1);
    expect(ctx.threads[0].status).toBe("busy");
    expect(ctx.listMeta.totals["/p"]).toBe(1);
    await act(() => vi.advanceTimersByTimeAsync(5000));
    expect(threadListCalls()).toHaveLength(3);
  });

  it("后端一直取不到时保留占位（最多重试 8 次）", async () => {
    vi.useFakeTimers();
    fetchMock.mockImplementation((url) =>
      String(url).endsWith("/demo-presets") ? demoRes(false) : json({ threads: [], totals: {}, projects: [] }),
    );
    act(() => ctx.surfaceThread("new", { message: { id: "m", type: "human", content: "hi" }, workspace: null }));
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(demoPresetCalls()).toHaveLength(1);
    expect(threadListCalls()).toHaveLength(8);
    expect(String(threadListCalls()[0][0])).toMatch(/&project=$/);
    expect(ctx.threads.map((t) => t.thread_id)).toEqual(["new"]);
  });
});

describe("addProject / removeProject", () => {
  it("演示项目设置被拒绝时给出操作提示", async () => {
    const refusal = { code: "DEMO_SETTINGS_READ_ONLY", message: "Demo settings are read-only." };
    fetchMock.mockReturnValueOnce(json(refusal, 403));
    await expect(ctx.addProject("/project")).rejects.toThrow("演示模式下不能添加或移除项目。请为本次对话创建工作区。");
    fetchMock.mockReturnValueOnce(json(refusal, 403));
    await expect(ctx.removeProject("/project")).rejects.toThrow("演示模式下不能添加或移除项目。请为本次对话创建工作区。");
    localStorage.setItem("td.lang", "en");
    render(<NuqsTestingAdapter><LangProvider><ThreadProvider><Probe /></ThreadProvider></LangProvider></NuqsTestingAdapter>);
    fetchMock.mockReturnValueOnce(json(refusal, 403));
    await expect(ctx.addProject("/project")).rejects.toThrow("Projects cannot be added or removed in demo mode. Create a workspace for this conversation.");
    localStorage.removeItem("td.lang");
  });

  it("登记成功后按后端返回的规范路径加入；失败抛出后端原因", async () => {
    const reg = { path: "/real/p", added_at: "2026-10-02T00:00:00Z" };
    fetchMock.mockReturnValueOnce(json(reg, 201));
    await act(() => ctx.addProject("/link/p"));
    expect(fetchMock.mock.calls[0][0]).toBe("/api/projects");
    expect(ctx.listMeta.projects).toEqual([reg]);
    fetchMock.mockReturnValueOnce(json({ detail: "Path does not exist: /x" }, 400));
    await expect(ctx.addProject("/x")).rejects.toThrow("Path does not exist");
    expect(ctx.listMeta.projects).toEqual([reg]);

    fetchMock.mockReturnValueOnce(json({ path: "/real/p" }));
    await act(() => ctx.removeProject("/real/p"));
    expect(fetchMock.mock.calls[2][0]).toBe("/api/projects?path=%2Freal%2Fp");
    expect(fetchMock.mock.calls[2][1]).toMatchObject({ method: "DELETE" });
    expect(ctx.listMeta.projects).toEqual([]);
  });
});

describe("owned threads and demo filtering", () => {
  it("does not send x-owned-threads header when demo mode is off", async () => {
    window.localStorage.setItem(OWNED_THREADS_KEY, JSON.stringify(["owned-1"]));
    fetchMock.mockImplementation((url) =>
      String(url).endsWith("/demo-presets")
        ? demoRes(false)
        : json({ threads: [row("owned-1", null, "mine")], totals: { "": 1 }, projects: [] }),
    );

    await act(async () => {
      await ctx.getThreads();
      await ctx.loadMoreThreads(null, 1);
    });

    expect(threadListCalls()).toHaveLength(2);
    for (const [, init] of threadListCalls()) {
      const headers = new Headers((init as RequestInit | undefined)?.headers);
      expect(headers.has("x-owned-threads")).toBe(false);
    }
  });

  it("sends owned thread ids from localStorage in the thread-list request header only in demo mode", async () => {
    window.localStorage.setItem(OWNED_THREADS_KEY, JSON.stringify(["owned-1"]));
    fetchMock
      .mockReturnValueOnce(demoRes(true))
      .mockReturnValueOnce(json({ threads: [row("owned-1", null, "mine")], totals: { "": 1 }, projects: [] }));

    await act(async () => {
      await ctx.getThreads();
    });

    const headers = new Headers((threadListCalls()[0][1] as RequestInit | undefined)?.headers);
    expect(JSON.parse(headers.get("x-owned-threads") ?? "null")).toEqual(["owned-1"]);
  });

  it("does not cache a failed /demo-presets probe as non-demo", async () => {
    window.localStorage.setItem(OWNED_THREADS_KEY, JSON.stringify(["owned-1"]));
    fetchMock
      .mockRejectedValueOnce(new TypeError("network down"))
      .mockReturnValueOnce(json({ threads: [], totals: {}, projects: [] }))
      .mockReturnValueOnce(demoRes(true))
      .mockReturnValueOnce(json({ threads: [], totals: {}, projects: [] }));

    await act(async () => {
      await ctx.getThreads();
    });
    await act(async () => {
      await ctx.getThreads();
    });

    expect(demoPresetCalls()).toHaveLength(2);
    const headers = new Headers((threadListCalls()[1][1] as RequestInit | undefined)?.headers);
    expect(JSON.parse(headers.get("x-owned-threads") ?? "null")).toEqual(["owned-1"]);
  });

  it("handles localStorage errors gracefully and sends an empty owned list in demo mode", async () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("SecurityError");
    });
    fetchMock
      .mockReturnValueOnce(demoRes(true))
      .mockReturnValueOnce(json({ threads: [], totals: {}, projects: [] }));

    let got: unknown[] = ["stale"];
    await act(async () => {
      got = await ctx.getThreads();
    });

    expect(got).toEqual([]);
    const headers = new Headers((threadListCalls()[0][1] as RequestInit | undefined)?.headers);
    expect(JSON.parse(headers.get("x-owned-threads") ?? "null")).toEqual([]);
  });

  it("surfaceThread records the thread id and queries across groups when workspace is omitted", async () => {
    vi.useFakeTimers();
    act(() => ctx.surfaceThread("t-created"));
    expect(loadOwnedThreads()).toContain("t-created");

    fetchMock
      .mockReturnValueOnce(demoRes(true))
      .mockReturnValueOnce(json({
        threads: [{ ...row("t-created", "/ws/.studio-demo-workspaces/t-created", "Live run"), status: "idle" }],
        totals: { "/ws/.studio-demo-workspaces/t-created": 1 },
        projects: [],
      }));
    await act(() => vi.advanceTimersByTimeAsync(250));
    expect(String(threadListCalls()[0][0])).toBe("/api/thread-list?assistantId=topdown_agent&limit=10");
    const headers = new Headers((threadListCalls()[0][1] as RequestInit | undefined)?.headers);
    expect(JSON.parse(headers.get("x-owned-threads") ?? "null")).toContain("t-created");
    expect(ctx.threads.map((t) => t.thread_id)).toEqual(["t-created"]);
  });

  it("surfaces a thread immediately when addOwnedThread is called externally (live preset)", async () => {
    vi.useFakeTimers();
    act(() => {
      addOwnedThread("t-preset");
    });
    expect(ctx.threads.map((t) => t.thread_id)).toEqual(["t-preset"]);

    fetchMock
      .mockReturnValueOnce(demoRes(true))
      .mockReturnValueOnce(json({
        threads: [{ ...row("t-preset", "/ws/.studio-demo-workspaces/t-preset"), metadata: { title: "Preset", title_by: "user" } }],
        totals: {},
        projects: [],
      }));
    await act(() => vi.advanceTimersByTimeAsync(250));
    expect(ctx.threads[0].metadata).toEqual({ title: "Preset", title_by: "user" });
  });

  it("filters SDK fallback results in demo mode (including X-Studio-Demo header with empty presets)", async () => {
    window.localStorage.setItem(OWNED_THREADS_KEY, JSON.stringify(["owned-a", "ex-1"]));
    sdkSearch.mockResolvedValue([row("owned-a", null, "A"), row("other-b", null, "B"), row("ex-1", null, "EX")]);
    fetchMock.mockImplementation((url) =>
      String(url).endsWith("/demo-presets")
        ? demoRes(true, [{ id: "ex", kind: "example", thread_id: "ex-1" }])
        : Promise.resolve(new Response("down", { status: 500 })),
    );

    let got: Array<{ thread_id: string }> = [];
    await act(async () => {
      got = (await ctx.getThreads()) as Array<{ thread_id: string }>;
    });
    expect(got.map((t) => t.thread_id)).toEqual(["owned-a"]);

    // When X-Studio-Demo is "1" even with empty presets, demo filtering still applies via lib/demo-mode.ts.
    window.localStorage.setItem(OWNED_THREADS_KEY, JSON.stringify(["owned-a"]));
    fetchMock.mockImplementation((url) =>
      String(url).endsWith("/demo-presets")
        ? demoRes(true, [])
        : Promise.resolve(new Response("down", { status: 500 })),
    );
    await act(async () => {
      got = (await ctx.getThreads()) as Array<{ thread_id: string }>;
    });
    expect(got.map((t) => t.thread_id)).toEqual(["owned-a"]);
  });

  it("filters the SDK fallback list when the /demo-presets probe fails (unknown counts as demo)", async () => {
    window.localStorage.setItem(OWNED_THREADS_KEY, JSON.stringify(["owned-a"]));
    sdkSearch.mockResolvedValue([row("owned-a", null, "A"), row("other-b", null, "B")]);
    fetchMock.mockImplementation((url) =>
      String(url).endsWith("/demo-presets")
        ? Promise.reject(new TypeError("network down"))
        : Promise.resolve(new Response("down", { status: 500 })),
    );

    let got: Array<{ thread_id: string }> = [];
    await act(async () => {
      got = (await ctx.getThreads()) as Array<{ thread_id: string }>;
    });
    expect(got.map((t) => t.thread_id)).toEqual(["owned-a"]);
  });

  it("treats a /demo-presets 5xx as unknown-so-demo for the list request and does not cache it", async () => {
    window.localStorage.setItem(OWNED_THREADS_KEY, JSON.stringify(["owned-1"]));
    fetchMock
      .mockReturnValueOnce(Promise.resolve(new Response("boom", { status: 502 })))
      .mockReturnValueOnce(json({ threads: [], totals: {}, projects: [] }))
      .mockReturnValueOnce(demoRes(false))
      .mockReturnValueOnce(json({ threads: [], totals: {}, projects: [] }));

    await act(async () => {
      await ctx.getThreads();
    });
    const first = new Headers((threadListCalls()[0][1] as RequestInit | undefined)?.headers);
    expect(JSON.parse(first.get("x-owned-threads") ?? "null")).toEqual(["owned-1"]);

    await act(async () => {
      await ctx.getThreads();
    });
    expect(demoPresetCalls()).toHaveLength(2);
    const second = new Headers((threadListCalls()[1][1] as RequestInit | undefined)?.headers);
    expect(second.has("x-owned-threads")).toBe(false);
  });

  it("treats a /demo-presets 503 as demo mode and caches it", async () => {
    window.localStorage.setItem(OWNED_THREADS_KEY, JSON.stringify(["owned-1"]));
    fetchMock.mockImplementation((url) =>
      String(url).endsWith("/demo-presets")
        ? Promise.resolve(new Response("unavailable", { status: 503 }))
        : json({ threads: [], totals: {}, projects: [] }),
    );

    await act(async () => {
      await ctx.getThreads();
      await ctx.getThreads();
    });

    expect(demoPresetCalls()).toHaveLength(1);
    for (const [, init] of threadListCalls()) {
      const headers = new Headers((init as RequestInit | undefined)?.headers);
      expect(JSON.parse(headers.get("x-owned-threads") ?? "null")).toEqual(["owned-1"]);
    }
  });
});
