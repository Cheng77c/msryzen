import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook } from "@testing-library/react";

import type { GraphDocV3 } from "@/lib/graph-doc";

const reportStartupItem = vi.fn();
vi.mock("@/lib/startup-marks", () => ({ reportStartupItem: (...a: unknown[]) => reportStartupItem(...a) }));

import { useGraphDocSync } from "./use-graph-doc-sync";

const serverDoc = (): GraphDocV3 => ({
  schema_version: 3, active_tab_id: "tab-1",
  panel_active: { "top-down": null, "bottom-up": "tab-1" },
  tabs: [{
    tab_id: "tab-1", panel: "bottom-up", title: "G", origin: "user",
    steps: [], edges: [], positions: {}, runs: [], selection: [], raw_paths: [],
  }],
  updated_at: "t-1",
});
const res = (status: number, body: unknown = {}) =>
  ({ ok: status >= 200 && status < 300, status, json: async () => body }) as Response;
const settle = (ms = 0) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });

describe("useGraphDocSync — canvas startup mark (F1)", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    reportStartupItem.mockClear();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("reports false and writes nothing on a failed read, true on retry, and true only once", async () => {
    let getOk = false;
    const puts: unknown[] = [];
    vi.stubGlobal("fetch", vi.fn(async (_u: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "PUT") { puts.push(init.body); return res(200, { ok: true, version: 5 }); }
      return getOk ? res(200, { doc: serverDoc(), version: 4 }) : res(500);
    }));

    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await settle();
    expect(reportStartupItem.mock.calls).toEqual([["canvas", false]]);
    expect(puts).toHaveLength(0);

    getOk = true;
    await act(async () => { await result.current.retryLoad(); });
    expect(reportStartupItem.mock.calls).toEqual([["canvas", false], ["canvas", true]]);

    await settle(7000); // several poll ticks: polling must not report again
    expect(reportStartupItem.mock.calls.filter((c) => c[1] === true)).toHaveLength(1);
    expect(reportStartupItem).toHaveBeenCalledTimes(2);
  });

  it("reports the canvas as ready with no_thread when no conversation is open, without any request", async () => {
    const f = vi.fn(async () => res(200, {}));
    vi.stubGlobal("fetch", f);
    renderHook(() => useGraphDocSync(null));
    await settle(5000);
    expect(reportStartupItem.mock.calls).toEqual([["canvas", true, "no_thread"]]);
    expect(f).not.toHaveBeenCalled();
  });

  it("with a conversation open the report carries no no_thread flag (unchanged)", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => res(200, { doc: serverDoc(), version: 4 })));
    renderHook(() => useGraphDocSync("t-1"));
    await settle();
    expect(reportStartupItem.mock.calls).toEqual([["canvas", true]]);
  });
});
