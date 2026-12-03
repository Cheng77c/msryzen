import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useDagTabStatus } from "./useDagTabStatus";

vi.mock("@/lib/tool-registry/registry", () => ({ noteRev: vi.fn() }));

const okBody = (steps: Record<string, unknown>) =>
  ({ ok: true, json: async () => ({ steps }) }) as Response;

describe("useDagTabStatus — a failing poll is marked, not hidden", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  const step = { node_id: "n1", status: "RUNNING", output_files: [], error_message: null };

  it("reports stale when polls fail, keeps the last statuses, and clears on recovery", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(okBody({ search: step }))
      .mockResolvedValueOnce({ ok: false, status: 500, json: async () => ({}) } as Response)
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValue(okBody({ search: step }));
    vi.stubGlobal("fetch", fetchMock);
    const onStale = vi.fn();

    const { result } = renderHook(() =>
      useDagTabStatus("t", "tab", ["tab"], 0, null, "bottom-up", onStale),
    );
    await act(async () => { await vi.advanceTimersByTimeAsync(10); });
    expect(result.current.get("search")?.status).toBe("RUNNING");
    expect(onStale).not.toHaveBeenCalledWith(true);

    // two failed polls in a row: the screen is no longer trustworthy
    await act(async () => { await vi.advanceTimersByTimeAsync(2500); });
    expect(onStale).toHaveBeenLastCalledWith(true);
    expect(result.current.get("search")?.status).toBe("RUNNING"); // last known kept

    await act(async () => { await vi.advanceTimersByTimeAsync(1300); });
    expect(onStale).toHaveBeenLastCalledWith(false);
  });
});
