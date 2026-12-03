import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook } from "@testing-library/react";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { useGraphDocSync } from "./use-graph-doc-sync";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


function makeTab(tabId: string): GraphTab {
  return {
    tab_id: tabId, panel: "bottom-up", title: "Server graph", origin: "user",
    steps: [{ step_id: "s1", tool: "msfragger-closed" }],
    edges: [], positions: {}, runs: [], selection: [], raw_paths: [],
  };
}
const serverDoc = (): GraphDocV3 => ({
  schema_version: 3, active_tab_id: "tab-1",
  panel_active: { "top-down": null, "bottom-up": "tab-1" },
  tabs: [makeTab("tab-1")], updated_at: "t-1",
});

const res = (status: number, body: unknown = {}) =>
  ({ ok: status >= 200 && status < 300, status, json: async () => body }) as Response;

const settle = (ms = 0) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });

describe("useGraphDocSync — a failed read is not an empty document (N11)", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("flags the error, writes nothing, and recovers on retry", async () => {
    let getOk = false;
    const puts: unknown[] = [];
    vi.stubGlobal("fetch", vi.fn(async (_u: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "PUT") { puts.push(JSON.parse(String(init.body))); return res(200, { ok: true, version: 5 }); }
      return getOk ? res(200, { doc: serverDoc(), version: 4 }) : res(500);
    }));

    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await settle(10);
    expect(result.current.loading).toBe(false);
    expect(result.current.loadError).toBe(true);
    // not presented as an empty document the next save could push to the server
    expect(result.current.doc).toBeNull();

    // whatever the user does, nothing reaches the server
    act(() => { result.current.addTab(); });
    await settle(1000);
    expect(puts).toHaveLength(0);

    getOk = true;
    await act(async () => { await result.current.retryLoad(); });
    expect(result.current.loadError).toBe(false);
    expect(result.current.doc!.tabs[0].title).toBe("Server graph");

    act(() => { result.current.patchTab("tab-1", { title: "s1" }); });
    await settle(500);
    expect(puts).toHaveLength(1);
    expect((puts[0] as { base_version: number }).base_version).toBe(4);
  });

  it("a thrown network error on read is a read failure too", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await settle(10);
    expect(result.current.loadError).toBe(true);
  });

  it("a thread with no document yet is still just a new empty graph", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => res(200, { doc: null, version: 0 })));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await settle(10);
    expect(result.current.loadError).toBe(false);
    expect(result.current.doc!.tabs).toHaveLength(1);
  });
});

describe("useGraphDocSync — a failed write is retried, bounded, and marked", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  function stub(putStatuses: Array<number | "throw">) {
    const puts: number[] = [];
    let i = 0;
    vi.stubGlobal("fetch", vi.fn(async (_u: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method !== "PUT") return res(200, { doc: serverDoc(), version: 1 });
      const s = putStatuses[Math.min(i++, putStatuses.length - 1)];
      puts.push(i);
      if (s === "throw") throw new TypeError("Failed to fetch");
      return s === 200 ? res(200, { ok: true, version: 2, updated_at: "t-2" }) : res(s);
    }));
    return puts;
  }

  it("resends after a transient failure and ends clean", async () => {
    const puts = stub([500, "throw", 200]);
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await settle(10);
    act(() => { result.current.patchTab("tab-1", { title: "a" }); });
    await settle(30_000);
    expect(puts).toHaveLength(3);
    expect(result.current.saveError).toBe(false);
  });

  it("gives up after a bounded number of tries and says so; retrySave resends", async () => {
    const puts = stub([503]);
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await settle(10);
    act(() => { result.current.patchTab("tab-1", { title: "a" }); });
    await settle(60_000);
    const attempts = puts.length;
    expect(attempts).toBeGreaterThanOrEqual(2);
    // P5-W2 (R1-N11): one automatic retry round after the first successful poll, never more
    expect(attempts).toBeLessThanOrEqual(8);
    expect(result.current.saveError).toBe(true);

    await settle(60_000); // no endless loop
    expect(puts).toHaveLength(attempts);

    act(() => { void result.current.retrySave(); });
    await settle(60_000);
    expect(puts.length).toBeGreaterThan(attempts);
  });
});
