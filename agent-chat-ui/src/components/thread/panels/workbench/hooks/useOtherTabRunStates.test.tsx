// P5-N2: the dots of the graphs that are not on the canvas follow the back end's tab state,
// and an older back end (no tab_state) is read the way it always was.
import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphTab } from "@/lib/graph-doc";
import { only } from "../../../../../contracts/load";
import { useOtherTabRunStates } from "./useOtherTabRunStates";

const activityMock = vi.hoisted(() => ({ jobsSignal: 0 }));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({
    rowStateOf: () => "idle",
    unreadOf: () => false,
    notify: { system: false, showTitle: true },
    setNotify: async () => {},
    focus: null,
    jobsSignal: activityMock.jobsSignal,
    goalSignal: 0,
  }),
}));

const tab = (id: string, steps: string[]) =>
  ({ tab_id: id, panel: "bottom-up", steps: steps.map((step_id) => ({ step_id, tool: "t" })) }) as unknown as GraphTab;

async function dots(body: unknown, stepIds: string[]) {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(body), { status: 200 })));
  const tabs = [tab("other", stepIds)];
  const { result } = renderHook(() => useOtherTabRunStates("th", tabs, "active"));
  await act(async () => { await Promise.resolve(); await Promise.resolve(); await Promise.resolve(); });
  return result.current.get("other") ?? null;
}

describe("useOtherTabRunStates", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

  const fixture = (id: string) => only("dag-tab-status").find((f) => f.id === `dag-tab-status/${id}`)!.response;

  it("a run waiting for a decision outranks the rest (tab_state, not run.state)", async () => {
    expect(await dots(fixture("needs-decision"), ["convert"])).toBe("decision");
  });
  it("a failed run is failed, whatever steps the graph now has", async () => {
    expect(await dots(fixture("failed-shards"), ["something-else"])).toBe("failed");
  });
  it("recorded as running, nothing in flight: the hedged dot", async () => {
    expect(await dots(fixture("run-running-no-node"), ["convert"])).toBe("recorded");
  });
  it("an older back end: steps decide, as before", async () => {
    expect(await dots({ steps: { a: { status: "RUNNING" } } }, ["a"])).toBe("running");
    expect(await dots({ steps: { a: { status: "FAILED" } } }, ["a"])).toBe("failed");
    expect(await dots({ steps: { a: { status: "COMPLETED" } } }, ["a"])).toBeNull();
    expect(await dots({ steps: { a: { status: "FAILED" } }, run: { state: "NEEDS_DECISION" } }, ["a"])).toBe("decision");
  });
});

describe("useOtherTabRunStates: event-driven refresh", () => {
  beforeEach(() => {
    activityMock.jobsSignal = 0;
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("does not poll on a 10s interval when idle, and refreshes on jobs topic event", async () => {
    const fetchMock = vi.fn(async () =>
      new Response(JSON.stringify({ steps: { s: { status: "COMPLETED" } } }), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const tabs = [tab("other", ["s"])];
    const { rerender } = renderHook(() => useOtherTabRunStates("th", tabs, "active"));
    await act(async () => {
      for (let i = 0; i < 4; i++) await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10 * 60_000);
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    activityMock.jobsSignal += 1;
    rerender();
    await act(async () => {
      for (let i = 0; i < 4; i++) await Promise.resolve();
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});

describe("useOtherTabRunStates: run_summary", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

  it("hands every graph's summary to the caller; a back end without one gives none", async () => {
    const bodies: Record<string, unknown> = {
      a: { steps: {}, run_summary: { status: "completed", run_index: 1, run_count: 1 } },
      b: { steps: {} },
    };
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const id = new URL(url, "http://x").searchParams.get("tab_id")!;
      return new Response(JSON.stringify(bodies[id]), { status: 200 });
    }));
    const got: Array<ReadonlyMap<string, { status: string }>> = [];
    const tabs = [tab("a", ["s"]), tab("b", ["s"])];
    renderHook(() => useOtherTabRunStates("th", tabs, "active", (m) => got.push(m)));
    await act(async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); });
    const last = got[got.length - 1];
    expect(last.get("a")?.status).toBe("completed");
    expect(last.has("b")).toBe(false);
  });
});

