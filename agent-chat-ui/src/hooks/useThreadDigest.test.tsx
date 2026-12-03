import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LITE_THREAD_STORAGE_KEY } from "@/lib/lite-thread-flag";

import { __resetThreadDigestStore, useThreadDigest } from "./useThreadDigest";

const digest = (total: number) => ({
  tip: "tip",
  total,
  title: "标题",
  job_submissions: [],
  artifacts: [],
  token: { latest: null, recent: [], totals: { input: 0, cached: 0, output: 0 }, calls: 0 },
  registrations: 0,
  has_terminal: false,
  has_plan_result: false,
});

let fetchMock: ReturnType<typeof vi.fn>;
const reply = (status: number, body?: unknown) =>
  Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });

beforeEach(() => {
  __resetThreadDigestStore();
  fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
  window.localStorage.setItem(LITE_THREAD_STORAGE_KEY, "1");
});
afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("useThreadDigest", () => {
  it("开关关：不请求，digest 为 null、不处于加载中", () => {
    window.localStorage.clear();
    const { result } = renderHook(() => useThreadDigest("t1"));
    expect(result.current).toMatchObject({ digest: null, loading: false });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("没有线程：不请求", () => {
    const { result } = renderHook(() => useThreadDigest(null));
    expect(result.current.digest).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("开：请求 /thread-digest，加载中 loading，到达后给 digest", async () => {
    fetchMock.mockReturnValue(reply(200, digest(7)));
    const { result } = renderHook(() => useThreadDigest("t1"));
    expect(result.current.loading).toBe(true);
    await waitFor(() => expect(result.current.digest?.total).toBe(7));
    expect(result.current.loading).toBe(false);
    expect(String(fetchMock.mock.calls[0][0])).toContain("/thread-digest?thread_id=t1");
  });

  it("两个使用者同一线程只请求一次", async () => {
    fetchMock.mockReturnValue(reply(200, digest(1)));
    const a = renderHook(() => useThreadDigest("t1"));
    const b = renderHook(() => useThreadDigest("t1"));
    await waitFor(() => expect(b.result.current.digest?.total).toBe(1));
    expect(a.result.current.digest?.total).toBe(1);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("501 与失败：digest 为 null 且不再加载（回到旧计算）", async () => {
    fetchMock.mockReturnValue(reply(501));
    const { result } = renderHook(() => useThreadDigest("t1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.digest).toBeNull();
  });

  it("refresh：保留旧摘要直到新的到达", async () => {
    fetchMock.mockReturnValueOnce(reply(200, digest(1)));
    const { result } = renderHook(() => useThreadDigest("t1"));
    await waitFor(() => expect(result.current.digest?.total).toBe(1));
    let resolve!: (v: unknown) => void;
    fetchMock.mockReturnValueOnce(new Promise((r) => (resolve = r)));
    act(() => result.current.refresh());
    expect(result.current.digest?.total).toBe(1);
    expect(result.current.loading).toBe(false);
    await act(async () => resolve({ ok: true, status: 200, json: () => Promise.resolve(digest(9)) }));
    expect(result.current.digest?.total).toBe(9);
  });

  it("换线程：不显示上一个线程的摘要", async () => {
    fetchMock.mockReturnValueOnce(reply(200, digest(1)));
    const { result, rerender } = renderHook(({ id }) => useThreadDigest(id), {
      initialProps: { id: "t1" },
    });
    await waitFor(() => expect(result.current.digest?.total).toBe(1));
    fetchMock.mockReturnValueOnce(new Promise(() => {}));
    rerender({ id: "t2" });
    expect(result.current.digest).toBeNull();
    expect(result.current.loading).toBe(true);
  });
});
