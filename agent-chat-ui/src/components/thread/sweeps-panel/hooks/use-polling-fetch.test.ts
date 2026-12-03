import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { usePollingFetch } from "./use-polling-fetch";

describe("usePollingFetch backoff", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("exposes consecutiveFailures that grows on error and resets on success", async () => {
    let shouldFail = true;
    const fetcher = vi.fn(async () => {
      if (shouldFail) throw new Error("500 boom");
      return "ok";
    });

    const { result } = renderHook(() => usePollingFetch(fetcher, 4_000, []));

    // first tick fires immediately on mount
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(result.current.consecutiveFailures).toBe(1);
    expect(result.current.error).not.toBeNull();
    expect(result.current.settled).toBe(true);

    // backed-off retry (interval × min(1+1,4) = 8s) → second failure
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8_000);
    });
    expect(result.current.consecutiveFailures).toBe(2);

    // recover: the next retry (× min(2+1,4) = 12s) succeeds
    shouldFail = false;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(16_000);
    });
    expect(result.current.consecutiveFailures).toBe(0);
    expect(result.current.data).toBe("ok");
    expect(result.current.error).toBeNull();
  });
});
