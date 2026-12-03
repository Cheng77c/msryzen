// 窗口化之后这个 hook 有三条不变量要锁死：首屏只铺最后一页、往前翻能把更旧的
// 拼回来、直播那份永远覆盖翻页取回来的同一条。加上 501（Standalone）与取数失败
// 时退回直通形态——那正是 m10-a 交付的第一版形状。
import { act, renderHook, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { useMessageWindow } from "./useMessageWindow";

type Msg = { id: string; type: string; content: string };

const all: Msg[] = Array.from({ length: 10 }, (_, i) => ({
  id: `m${i + 1}`,
  type: i % 2 === 0 ? "human" : "ai",
  content: `第 ${i + 1} 条`,
}));

let streamMessages: Msg[] = all;

vi.mock("@/providers/Stream", () => ({
  useStreamContext: () => ({ messages: streamMessages }),
}));

let searchParams = "";

function Wrapper({ children }: { children: ReactNode }) {
  return <NuqsTestingAdapter searchParams={searchParams}>{children}</NuqsTestingAdapter>;
}

function stubPages(pages: Record<string, unknown>, status = 200) {
  const calls: string[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    calls.push(url);
    const before = new URL(url, "http://x").searchParams.get("before") ?? "";
    return {
      ok: status === 200,
      status,
      json: async () => pages[before],
    } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return calls;
}

beforeEach(() => {
  vi.unstubAllGlobals();
  streamMessages = all;
  searchParams = "";
});

describe("useMessageWindow", () => {
  it("501 时退回直通：items 就是流里的整段对话", async () => {
    stubPages({}, 501);
    const { result } = renderHook(() => useMessageWindow("t1"), { wrapper: Wrapper });
    await waitFor(() => expect(result.current.items).toBe(streamMessages));
    expect(result.current.hasMore).toBe(false);
    expect(result.current.error).toBeNull();
  });

  it("取数失败也退回直通，不把错误抛给界面", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    }));
    const { result } = renderHook(() => useMessageWindow("t1"), { wrapper: Wrapper });
    await waitFor(() => expect(result.current.items).toBe(streamMessages));
    expect(result.current.hasMore).toBe(false);
    expect(result.current.error).toBeNull();
  });

  it("首屏只铺最后一页，loadMore 把更旧的一页拼在前面", async () => {
    const calls = stubPages({
      "": { messages: all.slice(5), next_before: "m6", has_more: true, total: 10 },
      m6: { messages: all.slice(0, 5), next_before: null, has_more: false, total: 10 },
    });
    const { result } = renderHook(() => useMessageWindow("t1"), { wrapper: Wrapper });

    await waitFor(() => expect(result.current.hasMore).toBe(true));
    expect(result.current.items.map((m) => m.id)).toEqual([
      "m6", "m7", "m8", "m9", "m10",
    ]);
    expect(calls[0]).toContain("limit=40");

    await act(async () => { await result.current.loadMore(); });
    expect(result.current.items.map((m) => m.id)).toEqual(all.map((m) => m.id));
    expect(result.current.hasMore).toBe(false);
    expect(result.current.isLoadingMore).toBe(false);
    expect(calls[1]).toContain("before=m6");
    // 往前翻按大页取：工具调用多的历史 40 条常只折成摘要里的几个计数。
    expect(calls[1]).toContain("limit=200");
  });

  it("同一条消息以直播那份为准（审批回环会重写它）", async () => {
    streamMessages = all.map((m) =>
      m.id === "m8" ? { ...m, content: "改过的第 8 条" } : m,
    );
    stubPages({
      "": { messages: all.slice(5), next_before: "m6", has_more: true, total: 10 },
    });
    const { result } = renderHook(() => useMessageWindow("t1"), { wrapper: Wrapper });
    await waitFor(() => expect(result.current.hasMore).toBe(true));
    const m8 = result.current.items.find((m) => m.id === "m8");
    expect(m8!.content).toBe("改过的第 8 条");
  });

  it("流还没给消息时不铺分页结果（否则渲染层会读到 undefined）", async () => {
    streamMessages = [];
    stubPages({
      "": { messages: all.slice(5), next_before: "m6", has_more: true, total: 10 },
    });
    const { result } = renderHook(() => useMessageWindow("t1"), { wrapper: Wrapper });
    await waitFor(() => expect(result.current.hasMore).toBe(true));
    expect(result.current.items).toEqual([]);
  });

  it("线程还没有 checkpoint 时也是直通", async () => {
    stubPages({
      "": { messages: [], next_before: null, has_more: false, total: 0 },
    });
    const { result } = renderHook(() => useMessageWindow("t1"), { wrapper: Wrapper });
    await waitFor(() => expect(result.current.items).toBe(streamMessages));
    expect(result.current.hasMore).toBe(false);
  });

  it("往前翻一次会连取几页，直到带回足够多看得见的消息（工具消息都折进摘要行）", async () => {
    // 每页只有一条人话、其余全是工具消息：按页翻，要翻很多次才看到东西。
    const page = (n: number): Msg[] => [
      { id: `h${n}`, type: "human", content: `第 ${n} 段` },
      ...Array.from({ length: 4 }, (_, k) => ({ id: `t${n}-${k}`, type: "tool", content: "x" })),
    ];
    const pages: Record<string, unknown> = { "": { messages: page(9), next_before: "h9", has_more: true, total: 50 } };
    for (let n = 8; n >= 1; n--) {
      pages[`h${n + 1}`] = { messages: page(n), next_before: `h${n}`, has_more: n > 1, total: 50 };
    }
    streamMessages = page(9);
    const calls = stubPages(pages);
    const { result } = renderHook(() => useMessageWindow("t1"), { wrapper: Wrapper });
    await waitFor(() => expect(result.current.hasMore).toBe(true));

    await act(async () => { await result.current.loadMore(); });
    const humans = result.current.items.filter((m) => m.type === "human");
    expect(humans.length).toBeGreaterThanOrEqual(7);       // 首屏 1 + 至少 6
    expect(calls.length).toBe(1 + 6);
    expect(result.current.hasMore).toBe(true);
  });

  it("一页里看得见的消息够了就不再连取", async () => {
    const texts: Msg[] = Array.from({ length: 6 }, (_, k) => ({ id: `x${k}`, type: "human", content: `第 ${k} 句` }));
    const calls = stubPages({
      "": { messages: all.slice(5), next_before: "m6", has_more: true, total: 20 },
      m6: { messages: texts, next_before: "x0", has_more: true, total: 20 },
    });
    const { result } = renderHook(() => useMessageWindow("t1"), { wrapper: Wrapper });
    await waitFor(() => expect(result.current.hasMore).toBe(true));
    await act(async () => { await result.current.loadMore(); });
    expect(calls.length).toBe(2);
  });
});
