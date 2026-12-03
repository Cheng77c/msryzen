import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { FocusJob } from "@/lib/thread-activity";
import { POLL_INTERVAL_ACTIVE, useTreePoller } from "./useTreePoller";

const streamMock = vi.hoisted(() => ({ isLoading: false }));
const activityMock = vi.hoisted(() => ({
  jobs: [] as FocusJob[],
  jobsSignal: 0,
}));

vi.mock("@/providers/Stream", () => ({ useStreamContext: () => streamMock }));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({
    rowStateOf: () => "idle",
    unreadOf: () => false,
    notify: { system: false, showTitle: true },
    setNotify: async () => {},
    focus: activityMock.jobs.length > 0
      ? {
          thread_id: "t1",
          state: "waiting_background",
          request_id: "r1",
          segment: null,
          active_run: null,
          wake: { pending: false, job_ids: [] },
          jobs: activityMock.jobs,
        }
      : null,
    jobsSignal: activityMock.jobsSignal,
    goalSignal: 0,
  }),
}));

const makeJob = (id: string, state: string): FocusJob => ({
  id,
  kind: "workflow",
  label: id,
  state,
  error_code: null,
  submitted_at: "2026-11-23T00:00:00Z",
  started_at: null,
  backgrounded_at: null,
  ended_at: null,
  request_id: "r1",
  will_wake: true,
});

describe("useTreePoller", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    streamMock.isLoading = false;
    activityMock.jobs = [];
    activityMock.jobsSignal = 0;
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("fetches once on thread open and makes zero additional requests over 10 minutes when idle", async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ trees: [] }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    renderHook(() => useTreePoller("t1"));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10 * 60_000);
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("polls every 2s while focus.jobs has RUNNING job and stops when terminal, plus refetches on submit and jobs event", async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ trees: [] }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    activityMock.jobs = [makeJob("j1", "RUNNING")];

    const { rerender } = renderHook(() => useTreePoller("t1"));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_ACTIVE);
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);

    // Stop polling once job completes.
    activityMock.jobs = [makeJob("j1", "COMPLETED")];
    rerender();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000);
    });
    const afterDone = fetchMock.mock.calls.length;
    expect(afterDone).toBe(2);

    // Local submit (isLoading flips true) triggers one fetch.
    streamMock.isLoading = true;
    rerender();
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(afterDone + 1);

    // SSE jobs event triggers one fetch.
    activityMock.jobsSignal += 1;
    rerender();
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(afterDone + 2);
  });
});
