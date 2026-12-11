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

  it("discards stale in-flight responses and clears data when resetKey changes or fetcher becomes null", async () => {
    let resolveOld!: (v: string) => void;
    let resolveNew!: (v: string) => void;
    const oldFetcher = vi.fn(() => new Promise<string>((r) => { resolveOld = r; }));
    const newFetcher = vi.fn(() => new Promise<string>((r) => { resolveNew = r; }));

    const { result, rerender } = renderHook(
      ({ fn, key }: { fn: (() => Promise<string>) | null; key: string }) =>
        usePollingFetch(fn, 10_000, [key], key),
      { initialProps: { fn: oldFetcher as (() => Promise<string>) | null, key: "run-a" } },
    );

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(oldFetcher).toHaveBeenCalledTimes(1);

    // Switch target to run-b while run-a is still in flight.
    rerender({ fn: newFetcher, key: "run-b" });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(newFetcher).toHaveBeenCalledTimes(1);

    // New target resolves first, then stale old target resolves late.
    await act(async () => {
      resolveNew("data-b");
      await Promise.resolve();
    });
    expect(result.current.data).toBe("data-b");

    await act(async () => {
      resolveOld("stale-data-a");
      await Promise.resolve();
    });
    expect(result.current.data).toBe("data-b");

    // Disabling fetcher clears stale data.
    rerender({ fn: null, key: "run-b" });
    expect(result.current.data).toBeNull();
  });
});
