import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { useThreadConfig } from "./useThreadConfig";

afterEach(() => vi.unstubAllGlobals());

it("creates the demo workspace and refreshes the selected conversation", async () => {
  let workspace: string | null = null;
  const fetcher = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method === "POST") workspace = "/w/personal";
    return { ok: true, json: async () => ({ thread_id: "t1", workspace, data_roots: [] }) };
  });
  vi.stubGlobal("fetch", fetcher);
  const { result } = renderHook(() => useThreadConfig("t1"));
  await waitFor(() => expect(result.current.config).not.toBeNull());
  expect(result.current.isReady).toBe(false);
  await act(async () => { await result.current.createDemoWorkspace(); });
  expect(fetcher).toHaveBeenCalledWith("/api/threads/t1/workspace", { method: "POST" });
  expect(result.current.isReady).toBe(true);
  expect(result.current.config?.workspace).toBe("/w/personal");
});

it("does not show the previous conversation's workspace after switching during creation", async () => {
  let finish!: () => void;
  let created = false;
  const pending = new Promise<void>((resolve) => { finish = () => { created = true; resolve(); }; });
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const id = String(input).includes("/b") ? "b" : "a";
    if (init?.method === "POST") await pending;
    const workspace = id === "b" ? "/w/b" : created ? "/w/a" : null;
    return { ok: true, json: async () => ({ thread_id: id, workspace, data_roots: [] }) };
  }));
  const { result, rerender } = renderHook(({ id }) => useThreadConfig(id), { initialProps: { id: "a" } });
  await waitFor(() => expect(result.current.config?.thread_id).toBe("a"));
  let creation!: Promise<void>;
  act(() => { creation = result.current.createDemoWorkspace(); });
  rerender({ id: "b" });
  await waitFor(() => expect(result.current.config?.thread_id).toBe("b"));
  await act(async () => { finish(); await creation; });
  expect(result.current.config?.thread_id).toBe("b");
  expect(result.current.config?.workspace).toBe("/w/b");
});
