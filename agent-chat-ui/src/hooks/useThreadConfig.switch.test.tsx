import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useThreadConfig } from "./useThreadConfig";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function jsonResponse(data: unknown) {
  return { ok: true, status: 200, json: async () => data } as Response;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("useThreadConfig thread switch isolation", () => {
  it("clears previous workspace immediately when switching to a thread with no workspace", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/threads/t1") {
          return jsonResponse({ thread_id: "t1", workspace: "/ws/a", data_roots: ["/data"] });
        }
        if (url === "/api/threads/t2") {
          return jsonResponse({ thread_id: "t2", workspace: null, data_roots: [] });
        }
        throw new Error(`unexpected ${url}`);
      }),
    );

    const { result, rerender } = renderHook(({ id }: { id: string | null }) => useThreadConfig(id), {
      initialProps: { id: "t1" as string | null },
    });

    await waitFor(() => expect(result.current.config?.workspace).toBe("/ws/a"));
    expect(result.current.isReady).toBe(true);

    rerender({ id: "t2" });

    // Even BEFORE t2's GET resolves, stale config from t1 must not remain active.
    expect(result.current.config).toBeNull();
    expect(result.current.isReady).toBe(false);

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.config?.thread_id).toBe("t2");
    expect(result.current.config?.workspace ?? null).toBeNull();
    expect(result.current.isReady).toBe(false);
  });

  it("ignores delayed GET response from previous thread after switching", async () => {
    const t1Get = deferred<Response>();
    const t2Get = deferred<Response>();

    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/threads/t1") return t1Get.promise;
        if (url === "/api/threads/t2") return t2Get.promise;
        throw new Error(`unexpected ${url}`);
      }),
    );

    const { result, rerender } = renderHook(({ id }: { id: string | null }) => useThreadConfig(id), {
      initialProps: { id: "t1" as string | null },
    });

    rerender({ id: "t2" });

    await act(async () => {
      t2Get.resolve(jsonResponse({ thread_id: "t2", workspace: null, data_roots: [] }));
      await t2Get.promise;
    });
    await waitFor(() => expect(result.current.config?.thread_id).toBe("t2"));

    // Late response from t1 must be dropped instead of overwriting t2!
    await act(async () => {
      t1Get.resolve(jsonResponse({ thread_id: "t1", workspace: "/ws/stale-a", data_roots: [] }));
      await t1Get.promise;
    });

    expect(result.current.config?.thread_id).toBe("t2");
    expect(result.current.config?.workspace ?? null).toBeNull();
    expect(result.current.isReady).toBe(false);
  });

  it("ignores delayed refresh triggered by setWorkspace on previous thread after switching", async () => {
    let t1GetCalls = 0;
    const t1SecondGet = deferred<Response>();

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = (init?.method ?? "GET").toUpperCase();
        if (url === "/api/threads/t1" && method === "GET") {
          t1GetCalls += 1;
          if (t1GetCalls === 1) {
            return jsonResponse({ thread_id: "t1", workspace: null, data_roots: [] });
          }
          return t1SecondGet.promise;
        }
        if (url === "/api/threads/t1/workspace" && method === "PUT") {
          return jsonResponse({ thread_id: "t1", workspace: "/ws/old-chosen", data_roots: [] });
        }
        if (url === "/api/threads/t2" && method === "GET") {
          return jsonResponse({ thread_id: "t2", workspace: null, data_roots: [] });
        }
        throw new Error(`unexpected ${method} ${url}`);
      }),
    );

    const { result, rerender } = renderHook(({ id }: { id: string | null }) => useThreadConfig(id), {
      initialProps: { id: "t1" as string | null },
    });

    await waitFor(() => expect(result.current.config?.thread_id).toBe("t1"));

    let pendingSet!: Promise<void>;
    act(() => {
      pendingSet = result.current.setWorkspace("/ws/old-chosen");
    });

    await waitFor(() => expect(t1GetCalls).toBe(2));

    rerender({ id: "t2" });
    await waitFor(() => expect(result.current.config?.thread_id).toBe("t2"));

    await act(async () => {
      t1SecondGet.resolve(jsonResponse({ thread_id: "t1", workspace: "/ws/old-chosen", data_roots: [] }));
      await pendingSet;
    });

    expect(result.current.config?.thread_id).toBe("t2");
    expect(result.current.config?.workspace ?? null).toBeNull();
    expect(result.current.isReady).toBe(false);
  });

  it("maps 409 WORKSPACE_LOCKED to WORKSPACE_LOCKED error code and written copy", async () => {
    window.localStorage.setItem("td.lang", "zh");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = (init?.method ?? "GET").toUpperCase();
        if (url === "/api/threads/t1" && method === "GET") {
          return jsonResponse({ thread_id: "t1", workspace: "/ws/a", data_roots: [] });
        }
        if (url === "/api/threads/t1/workspace" && method === "PUT") {
          return {
            ok: false,
            status: 409,
            json: async () => ({ error: "workspace is locked", code: "WORKSPACE_LOCKED" }),
          } as Response;
        }
        throw new Error(`unexpected ${method} ${url}`);
      }),
    );

    const { result } = renderHook(() => useThreadConfig("t1"));
    await waitFor(() => expect(result.current.config?.workspace).toBe("/ws/a"));

    let caught: (Error & { code?: string }) | null = null;
    await act(async () => {
      try {
        await result.current.setWorkspace("/ws/b");
      } catch (err) {
        caught = err as Error & { code?: string };
      }
    });
    expect(caught).not.toBeNull();
    expect(caught!.code).toBe("WORKSPACE_LOCKED");
    expect(caught!.message).toBe("会话开始后不能更换工作区");

    window.localStorage.setItem("td.lang", "en");
    let caughtEn: (Error & { code?: string }) | null = null;
    await act(async () => {
      try {
        await result.current.setWorkspace("/ws/c");
      } catch (err) {
        caughtEn = err as Error & { code?: string };
      }
    });
    expect(caughtEn!.code).toBe("WORKSPACE_LOCKED");
    expect(caughtEn!.message).toBe("Workspace cannot be changed after the conversation has started");
    window.localStorage.clear();
  });
});
