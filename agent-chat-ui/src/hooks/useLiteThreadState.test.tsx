import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LITE_THREAD_STORAGE_KEY } from "@/lib/lite-thread-flag";

import { useLiteThreadState } from "./useLiteThreadState";

const state = (id: string) => ({
  values: { messages: [{ id, type: "human", content: id }] },
  next: [],
  tasks: [],
  checkpoint: { checkpoint_id: id },
});

let fetchMock: ReturnType<typeof vi.fn>;
const reply = (status: number, body?: unknown) =>
  Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });

beforeEach(() => {
  fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
  window.localStorage.setItem(LITE_THREAD_STORAGE_KEY, "1");
});
afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("useLiteThreadState", () => {
  it("开关关（默认）：返回 undefined，不请求", () => {
    window.localStorage.clear();
    const { result } = renderHook(() => useLiteThreadState("t1", 3));
    expect(result.current).toBeUndefined();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("查询参数 ?liteThread=0 压过 localStorage", () => {
    window.history.pushState({}, "", "/?liteThread=0");
    const { result } = renderHook(() => useLiteThreadState("t1", 3));
    expect(result.current).toBeUndefined();
    expect(fetchMock).not.toHaveBeenCalled();
    window.history.pushState({}, "", "/");
  });

  it("没有线程（新会话）：返回 undefined", () => {
    const { result } = renderHook(() => useLiteThreadState(null, 3));
    expect(result.current).toBeUndefined();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("加载中给 isLoading 的外部状态（让 SDK 旁路内置读取），到达后给 data", async () => {
    fetchMock.mockReturnValue(reply(200, [state("c2"), state("c1")]));
    const { result } = renderHook(() => useLiteThreadState("t1", 3));
    expect(result.current).toMatchObject({ data: undefined, isLoading: true });
    await waitFor(() => expect(result.current?.isLoading).toBe(false));
    expect(result.current?.data).toHaveLength(2);
    const url = String(fetchMock.mock.calls[0][0]);
    expect(url).toContain("/thread-state-lite?thread_id=t1&tail=40&states=3");
  });

  it("501 与失败：回到 undefined（SDK 内置读取）", async () => {
    fetchMock.mockReturnValue(reply(501));
    const { result, rerender } = renderHook(({ id }) => useLiteThreadState(id, 3), {
      initialProps: { id: "t1" },
    });
    await waitFor(() => expect(result.current).toBeUndefined());
    fetchMock.mockReturnValue(reply(500));
    rerender({ id: "t2" });
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(result.current).toBeUndefined());
  });

  it("换线程：旧线程的数据不会漏给新线程", async () => {
    fetchMock.mockReturnValueOnce(reply(200, [state("a")]));
    const { result, rerender } = renderHook(({ id }) => useLiteThreadState(id, 3), {
      initialProps: { id: "t1" },
    });
    await waitFor(() => expect(result.current?.data).toHaveLength(1));
    fetchMock.mockReturnValueOnce(new Promise(() => {}));
    rerender({ id: "t2" });
    expect(result.current).toMatchObject({ data: undefined, isLoading: true });
  });

  it("mutate(id) 重新请求并返回最新数组（SDK 取 [0] 当 head）", async () => {
    fetchMock.mockReturnValueOnce(reply(200, [state("c1")]));
    const { result } = renderHook(() => useLiteThreadState("t1", 3));
    await waitFor(() => expect(result.current?.data).toHaveLength(1));
    fetchMock.mockReturnValueOnce(reply(200, [state("c3"), state("c2")]));
    let out: unknown;
    await act(async () => {
      out = await result.current!.mutate("t1");
    });
    expect((out as ReturnType<typeof state>[])[0].checkpoint.checkpoint_id).toBe("c3");
    expect(result.current?.data).toHaveLength(2);
    expect(String(fetchMock.mock.calls[1][0])).toContain("thread_id=t1");
  });
});
