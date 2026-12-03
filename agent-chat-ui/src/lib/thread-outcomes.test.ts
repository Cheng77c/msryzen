// Design tab-session-naming-a §3: the empty workbench's outcome entries.
import { afterEach, describe, expect, it, vi } from "vitest";

import type { SweepRun } from "./sweep-types";
import { fetchThreadOutcomes, latestOutput, latestSweep, normalizeOutputs, showOutcomes, sweepRecency } from "./thread-outcomes";

const sweep = (run_id: string, over: Partial<SweepRun> = {}): SweepRun => ({
  run_id, state: "COMPLETED", created_at: "2026-11-09T01:00:00Z", started_at: null, finished_at: null, ...over,
});
const out = (title: string, updated_at: string | null) => ({ title, type: "html", path: `/w/${title}`, version: 1, updated_at });
const noSteps = [{ steps: [] }];

describe("fetchThreadOutcomes", () => {
  afterEach(() => vi.unstubAllGlobals());

  function stubRequests(runs: unknown[]) {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.startsWith("/api/autosearch?")) return new Response(JSON.stringify({ runs }));
      if (url.includes("/thread-outputs?")) return new Response(JSON.stringify({ outputs: [] }));
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    return fetchMock;
  }

  it("keeps only runs belonging to the requested thread", async () => {
    const owned = { ...sweep("owned"), thread_id: "thread-a" };
    const ownedAgain = { ...sweep("owned-again"), thread_id: "thread-a" };
    const fetchMock = stubRequests([
      { ...sweep("legacy"), thread_id: null },
      sweep("missing-thread"),
      { ...sweep("other"), thread_id: "thread-b" },
      owned,
      ownedAgain,
    ]);

    const outcomes = await fetchThreadOutcomes("thread-a");
    expect(fetchMock).toHaveBeenCalledWith("/api/autosearch?thread_id=thread-a");
    expect(outcomes.sweeps).toEqual([owned, ownedAgain]);
    expect(showOutcomes(noSteps, outcomes)).toBe(true);
  });

  it("does not show an outcome entry for unowned runs alone", async () => {
    stubRequests([{ ...sweep("legacy"), thread_id: null }, sweep("missing-thread")]);

    const outcomes = await fetchThreadOutcomes("thread-a");
    expect(outcomes.sweeps).toEqual([]);
    expect(showOutcomes(noSteps, outcomes)).toBe(false);
  });
});

describe("showOutcomes", () => {
  it("no graph has steps and a sweep exists", () => {
    expect(showOutcomes(noSteps, { sweeps: [sweep("a")], outputs: [] })).toBe(true);
  });
  it("no graph has steps and an output exists", () => {
    expect(showOutcomes(noSteps, { sweeps: [], outputs: [out("r", null)] })).toBe(true);
  });
  it("both empty: the old empty state stays", () => {
    expect(showOutcomes(noSteps, { sweeps: [], outputs: [] })).toBe(false);
  });
  it("some graph has steps: the canvas stays", () => {
    expect(showOutcomes([{ steps: [] }, { steps: [{}] }], { sweeps: [sweep("a")], outputs: [out("r", null)] })).toBe(false);
  });
});

describe("normalizeOutputs", () => {
  it("accepts a bare array or a wrapper, keeps at most 20", () => {
    const rows = Array.from({ length: 25 }, (_, i) => ({ title: `t${i}`, path: `/p${i}`, version: 2, type: "html", updated_at: "2026-11-09T01:00:00Z" }));
    expect(normalizeOutputs(rows)).toHaveLength(20);
    expect(normalizeOutputs({ outputs: rows.slice(0, 2) })).toHaveLength(2);
    expect(normalizeOutputs({ items: rows.slice(0, 3) })).toHaveLength(3);
  });
  it("garbage is empty; an untitled item is named by its path", () => {
    expect(normalizeOutputs(null)).toEqual([]);
    expect(normalizeOutputs({ outputs: "x" })).toEqual([]);
    expect(normalizeOutputs([{ path: "/a/b/report.html" }])[0].title).toBe("report.html");
    expect(normalizeOutputs([{ version: 1 }])).toEqual([]);
  });
});

describe("latest / recency wording", () => {
  it("latest sweep by finish time, latest output by update time", () => {
    expect(latestSweep([sweep("old", { finished_at: "2026-11-08T01:00:00Z" }), sweep("new", { finished_at: "2026-11-09T01:00:00Z" })])?.run_id).toBe("new");
    expect(latestOutput([out("a", "2026-11-08T01:00:00Z"), out("b", "2026-11-09T01:00:00Z"), out("c", null)])?.title).toBe("b");
    expect(latestSweep([])).toBeNull();
  });
  it("state word and clock", () => {
    const at = new Date(2026, 10, 9, 14, 12).toISOString();
    expect(sweepRecency(sweep("a", { state: "COMPLETED", finished_at: at }))).toBe("已完成 · 14:12");
    expect(sweepRecency(sweep("a", { state: "RUNNING", created_at: "bad" }))).toBe("运行中");
  });
});
