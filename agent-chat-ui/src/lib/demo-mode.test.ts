import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fetchDemoInfo, useDemoMode, useDemoSettingsReadOnly } from "./demo-mode";

let fetchMock: ReturnType<typeof vi.fn>;
const presets = (demo: boolean) =>
  Promise.resolve(
    new Response(JSON.stringify({ presets: [] }), {
      status: 200,
      headers: { "content-type": "application/json", "X-Studio-Demo": demo ? "1" : "0" },
    }),
  );
const status = (code: number) => Promise.resolve(new Response("x", { status: code }));

beforeEach(() => {
  fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("fetchDemoInfo failure branches", () => {
  it("a 503 means demo mode with no examples", async () => {
    fetchMock.mockReturnValueOnce(status(503));
    const info = await fetchDemoInfo("/api");
    expect(info.demoMode).toBe(true);
    expect(info.failed).toBeUndefined();
  });

  it("a 5xx other than 503 is reported as failed", async () => {
    fetchMock.mockReturnValueOnce(status(500));
    expect((await fetchDemoInfo("/api")).failed).toBe(true);
  });

  it("a network error is reported as failed", async () => {
    fetchMock.mockRejectedValueOnce(new TypeError("network down"));
    expect((await fetchDemoInfo("/api")).failed).toBe(true);
  });
});

describe("demo hooks on a failed probe", () => {
  it("useDemoMode answers demo while the probe fails and settles on a later answer", async () => {
    vi.useFakeTimers();
    fetchMock.mockReturnValueOnce(status(500)).mockReturnValueOnce(presets(false));
    const { result } = renderHook(() => useDemoMode());
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(result.current).toBe(true);
    await act(() => vi.advanceTimersByTimeAsync(3500));
    expect(result.current).toBe(false);
  });

  it("useDemoSettingsReadOnly keeps the backend-guarded default on failure and then settles on the real answer", async () => {
    vi.useFakeTimers();
    fetchMock.mockRejectedValueOnce(new TypeError("down")).mockReturnValueOnce(presets(true));
    const { result } = renderHook(() => useDemoSettingsReadOnly());
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(result.current).toBe(false);
    await act(() => vi.advanceTimersByTimeAsync(3500));
    expect(result.current).toBe(true);
  });

  it("keeps the demo answer through quick retries, probes slowly after, and recovers when it succeeds", async () => {
    vi.useFakeTimers();
    fetchMock
      .mockImplementationOnce(() => status(500))
      .mockImplementationOnce(() => status(500))
      .mockImplementationOnce(() => status(500))
      .mockImplementationOnce(() => status(500))
      .mockImplementationOnce(() => status(500))
      .mockImplementation(() => presets(false));
    const { result } = renderHook(() => useDemoMode());
    await act(() => vi.advanceTimersByTimeAsync(20000));
    expect(result.current).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(4); // initial + 3 quick retries, no storm
    await act(() => vi.advanceTimersByTimeAsync(60000)); // slow probe 5 fails
    expect(result.current).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(5);
    await act(() => vi.advanceTimersByTimeAsync(60000)); // slow probe 6 succeeds
    expect(result.current).toBe(false);
    await act(() => vi.advanceTimersByTimeAsync(180000));
    expect(fetchMock).toHaveBeenCalledTimes(6); // stops once it succeeded
  });
});
