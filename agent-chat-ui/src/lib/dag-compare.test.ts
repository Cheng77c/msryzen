import { afterEach, describe, expect, it, vi } from "vitest";

import { compareKey, fetchDagCompare, isLiveRunState } from "./dag-compare";
import real from "./__fixtures__/dag-compare.real.json";

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const okFetch = (body: unknown, status = 200) =>
  vi.fn(async () => ({ ok: status < 400, status, json: async () => body }) as Response);

describe("fetchDagCompare", () => {
  it("asks for the listed graphs with the baseline, and never asks for a file to be written", async () => {
    const f = okFetch(real);
    vi.stubGlobal("fetch", f);
    const r = await fetchDagCompare("t1", ["tab_a", "tab_b"], "tab_a");
    expect(r.ok).toBe(true);
    const url = new URL(String((f.mock.calls[0] as unknown[])[0]), "http://x");
    expect(url.pathname).toBe("/api/dag-compare");
    expect(url.searchParams.get("thread_id")).toBe("t1");
    expect(url.searchParams.get("tab_ids")).toBe("tab_a,tab_b");
    expect(url.searchParams.get("baseline")).toBe("tab_a");
    expect(url.searchParams.get("write")).toBe("false");
  });

  it("asks for nodes with node_ids and not tab_ids, and the key tells nodes from graphs", async () => {
    const f = okFetch(real);
    vi.stubGlobal("fetch", f);
    await fetchDagCompare("t1", ["n1", "n2"], "n1", { by: "nodes" });
    const url = new URL(String((f.mock.calls[0] as unknown[])[0]), "http://x");
    expect(url.searchParams.get("node_ids")).toBe("n1,n2");
    expect(url.searchParams.has("tab_ids")).toBe(false);
    expect(url.searchParams.get("baseline")).toBe("n1");
    expect(url.searchParams.get("write")).toBe("false");
    expect(compareKey("t1", ["a", "b"], "a", "", "nodes")).not.toBe(compareKey("t1", ["a", "b"], "a", "", "tabs"));
  });

  it("classifies a refusal with the backend's reason, a non-JSON body and a dropped connection", async () => {
    vi.stubGlobal("fetch", okFetch({ ok: false, message: "2-6 members are compared, got 1" }, 400));
    expect(await fetchDagCompare("t1", ["a", "b"], "a")).toEqual({
      ok: false, kind: "http", status: 400, message: "2-6 members are compared, got 1",
    });
    vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError("x"); } }) as unknown as Response));
    expect(await fetchDagCompare("t1", ["a", "b"], "a")).toMatchObject({ ok: false, kind: "format" });
    vi.stubGlobal("fetch", okFetch({ nothing: true }));
    expect(await fetchDagCompare("t1", ["a", "b"], "a")).toMatchObject({ ok: false, kind: "format" });
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("fetch failed"); }));
    expect(await fetchDagCompare("t1", ["a", "b"], "a")).toMatchObject({ ok: false, kind: "network" });
  });

  it("one time limit covers the body: headers that arrive and a body that never does end as a timeout", async () => {
    vi.useFakeTimers();
    vi.stubGlobal("fetch", vi.fn((_u: string, init: RequestInit) =>
      Promise.resolve({
        ok: true, status: 200,
        json: () => new Promise((_res, rej) => init.signal?.addEventListener("abort", () => rej(new DOMException("a", "AbortError")))),
      } as unknown as Response)));
    const p = fetchDagCompare("t1", ["a", "b"], "a", { timeoutMs: 1000 });
    await vi.advanceTimersByTimeAsync(1001);
    expect(await p).toMatchObject({ ok: false, kind: "timeout" });
  });

  it("a caller's abort rejects, so the caller can drop the answer", async () => {
    vi.stubGlobal("fetch", vi.fn((_u: string, init: RequestInit) =>
      new Promise((_res, rej) => init.signal?.addEventListener("abort", () => rej(new DOMException("a", "AbortError"))))));
    const ctl = new AbortController();
    const p = fetchDagCompare("t1", ["a", "b"], "a", { signal: ctl.signal });
    ctl.abort();
    await expect(p).rejects.toBeTruthy();
  });
});

describe("helpers", () => {
  it("the target key differs by graphs, baseline and refresh, and by their order", () => {
    const k = compareKey("t", ["a", "b"], "a", "00");
    expect(compareKey("t", ["a", "b"], "a", "00")).toBe(k);
    expect(compareKey("t", ["a", "b"], "b", "00")).not.toBe(k);
    expect(compareKey("t", ["a", "b"], "a", "10")).not.toBe(k);
    expect(compareKey("t", ["b", "a"], "a", "00")).not.toBe(k);
    expect(compareKey("u", ["a", "b"], "a", "00")).not.toBe(k);
  });
  it("only a run still going has no result to compare", () => {
    expect(isLiveRunState("RUNNING")).toBe(true);
    expect(isLiveRunState("COMPLETED")).toBe(false);
    expect(isLiveRunState(null)).toBe(false);
  });
});
