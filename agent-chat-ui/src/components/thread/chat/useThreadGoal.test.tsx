/** 切换线程后，旧线程慢回来的回答不能覆盖新线程的目标（cx 审查 #9）。 */
import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { FocusEntry } from "@/lib/thread-activity";

const streamMock = vi.hoisted(() => ({ isLoading: false }));
const activityMock = vi.hoisted(() => ({
  focus: null as FocusEntry | null,
  goalSignal: 0,
}));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => streamMock }));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({
    rowStateOf: () => "idle",
    unreadOf: () => false,
    notify: { system: false, showTitle: true },
    setNotify: async () => {},
    focus: activityMock.focus,
    jobsSignal: 0,
    goalSignal: activityMock.goalSignal,
  }),
}));

import { useThreadGoal } from "./useThreadGoal";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  streamMock.isLoading = false;
  activityMock.focus = null;
  activityMock.goalSignal = 0;
});

function goalBody(objective: string) {
  return JSON.stringify({
    goal: { objective, status: "active", created_at: 0, turns: 0, auto_approvals: 0,
            budget: { max_turns: 60, max_hours: 24 }, reason: "" },
    available: true,
  });
}

describe("useThreadGoal", () => {
  it("忽略切换前那个线程慢回来的回答", async () => {
    let releaseA: (() => void) | null = null;
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        if (url.includes("/threads/A/")) {
          return new Promise<Response>((resolve) => {
            releaseA = () => resolve(new Response(goalBody("goal of A"), { status: 200 }));
          });
        }
        return Promise.resolve(new Response(goalBody("goal of B"), { status: 200 }));
      }),
    );
    const { result, rerender } = renderHook(({ id }) => useThreadGoal(id), {
      initialProps: { id: "A" as string | null },
    });
    rerender({ id: "B" });
    await waitFor(() => expect(result.current.goal?.objective).toBe("goal of B"));
    await act(async () => {
      releaseA?.();
    });
    expect(result.current.goal?.objective).toBe("goal of B");
  });

  it("切到没有线程时清空", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(goalBody("g"), { status: 200 })));
    const { result, rerender } = renderHook(({ id }) => useThreadGoal(id), {
      initialProps: { id: "A" as string | null },
    });
    await waitFor(() => expect(result.current.goal?.objective).toBe("g"));
    rerender({ id: null });
    await waitFor(() => expect(result.current.goal).toBeNull());
  });

  it("A→B→A：第一次 A 的慢回答不盖过后来的", async () => {
    const pending: ((body: string) => void)[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) =>
        url.includes("/threads/A/")
          ? new Promise<Response>((resolve) => {
              pending.push((body) => resolve(new Response(body, { status: 200 })));
            })
          : Promise.resolve(new Response(goalBody("goal of B"), { status: 200 })),
      ),
    );
    const { result, rerender } = renderHook(({ id }) => useThreadGoal(id), {
      initialProps: { id: "A" as string | null },
    });
    rerender({ id: "B" });
    rerender({ id: "A" });
    await waitFor(() => expect(pending.length).toBe(2));
    await act(async () => {
      pending[1](goalBody("A, paused"));
    });
    await waitFor(() => expect(result.current.goal?.objective).toBe("A, paused"));
    await act(async () => {
      pending[0](goalBody("A, stale"));
    });
    expect(result.current.goal?.objective).toBe("A, paused");
  });

  it("does not poll on a 5s timer when active, and refreshes on focus.goal.version or goal topic", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(async () => new Response(goalBody("active goal"), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    const { rerender } = renderHook(() => useThreadGoal("A"));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Advance 10 minutes while goal is active: zero 5s polling requests.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10 * 60_000);
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // focus.goal.version change triggers one refresh.
    activityMock.focus = {
      thread_id: "A",
      state: "waiting_background",
      request_id: "req-1",
      segment: null,
      active_run: null,
      wake: { pending: false, job_ids: [] },
      jobs: [],
      goal: { status: "active", version: "2" },
    };
    rerender();
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);

    // SSE goal topic signal triggers one refresh.
    activityMock.goalSignal += 1;
    rerender();
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });
});
