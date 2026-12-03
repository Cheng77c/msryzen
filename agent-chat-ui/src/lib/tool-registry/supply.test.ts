import { afterEach, describe, expect, it, vi } from "vitest";

import {
  SupplyError,
  clearToolPath,
  redetectTools,
  setToolLicense,
  setToolPath,
  fetchSupplyState,
  supplyKind,
  supplySource,
} from "./supply";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const base = { enabled: true, available: true } as const;

describe("supplyKind (E3): the one place that says what a tool's supply is", () => {
  it("reads the backend's state, switched-off first", () => {
    expect(supplyKind({ ...base, state: "ok", source: "bundled" })).toBe("ok");
    expect(supplyKind({ ...base, available: false, state: "missing", source: "missing" })).toBe("missing");
    expect(supplyKind({ ...base, available: false, state: "broken", source: "broken" })).toBe("broken");
    expect(supplyKind({ ...base, available: false, state: "unverified" })).toBe("unverified");
    expect(supplyKind({ ...base, available: false, state: "unconfirmed" })).toBe("unconfirmed");
    expect(supplyKind({ ...base, state: "ok", enabled: false })).toBe("disabled");
    expect(supplyKind({ ...base, state: "disabled", source: "disabled" })).toBe("disabled");
    // Switched off wins over whatever else the row says.
    expect(supplyKind({ ...base, available: false, state: "broken", enabled: false })).toBe("disabled");
  });

  it("an older backend without `state` keeps the three answers it always gave", () => {
    expect(supplyKind({ ...base })).toBe("ok");
    expect(supplyKind({ ...base, available: false })).toBe("broken");
    expect(supplyKind({ ...base, available: false, verified: false })).toBe("unverified");
  });

  it("names where a working program comes from, and only then", () => {
    expect(supplySource({ state: "ok", source: "bundled" })).toBe("bundled");
    expect(supplySource({ state: "ok", source: "installed" })).toBe("installed");
    expect(supplySource({ state: "ok", source: "configured" })).toBe("configured");
    expect(supplySource({ state: "missing", source: "missing" })).toBeNull();
    expect(supplySource({ state: "ok" })).toBeNull();
  });
});

const reply = (status: number, body: unknown = {}) =>
  vi.fn(async (_u: string, _i?: RequestInit) => ({ ok: status < 300, status, json: async () => body }) as Response);

describe("supply calls (E3)", () => {
  it("point a tool at a program: PUT with the path, the thread named, the answer returned", async () => {
    const f = reply(200, { name: "msfragger", rev: "r2", source: "configured", path: "/opt/MSFragger.jar" });
    vi.stubGlobal("fetch", f);
    const out = await setToolPath("msfragger", "/opt/MSFragger.jar", "t 1");
    expect(out.rev).toBe("r2");
    expect(String(f.mock.calls[0][0])).toMatch(/\/api\/tools\/msfragger\/path\?thread_id=t%201$/);
    expect(f.mock.calls[0][1]?.method).toBe("PUT");
    expect(JSON.parse(String(f.mock.calls[0][1]?.body))).toEqual({ path: "/opt/MSFragger.jar" });
  });

  it("a refused path carries the backend's reason and is a refusal, not a crash", async () => {
    vi.stubGlobal("fetch", reply(422, { detail: "没有这个文件：/x" }));
    const e = await setToolPath("msfragger", "/x", null).catch((err) => err);
    expect(e).toBeInstanceOf(SupplyError);
    expect(e.kind).toBe("refused");
    expect(e.reasons).toEqual(["没有这个文件：/x"]);
  });

  it("clear, license and redetect use their own routes", async () => {
    const f = reply(200, { rev: "r3", complete: true, found: 2, seconds: 1.2, warnings: [] });
    vi.stubGlobal("fetch", f);
    await clearToolPath("sage", null);
    await setToolLicense("ionquant", true, "2027-01-01", null);
    const r = await redetectTools();
    expect(r.complete).toBe(true);
    const calls = f.mock.calls.map(([u, i]) => `${i?.method} ${String(u).replace(/\?.*/, "").replace(/^\/api(?=\/api\/)/, "")}`);
    expect(calls).toEqual([
      "DELETE /api/tools/sage/path",
      "PUT /api/tools/ionquant/license",
      "POST /api/tools/redetect",
    ]);
    expect(JSON.parse(String(f.mock.calls[1][1]?.body))).toEqual({ confirmed: true, expires: "2027-01-01" });
  });

  it("a call that gets no answer is cut off at its limit and says so", async () => {
    vi.useFakeTimers();
    vi.stubGlobal("fetch", vi.fn((_u: unknown, init?: RequestInit) => new Promise((_res, rej) => {
      init?.signal?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
    })));
    const p = setToolPath("sage", "/x", null).catch((e) => e);
    await vi.advanceTimersByTimeAsync(16_000);
    const e = await p;
    expect(e).toBeInstanceOf(SupplyError);
    expect(e.kind).toBe("timeout");
  });

  it("the scan state of an older backend (404) reads as unknown, not as an error", async () => {
    vi.stubGlobal("fetch", reply(404));
    expect(await fetchSupplyState()).toBeNull();
  });
});
