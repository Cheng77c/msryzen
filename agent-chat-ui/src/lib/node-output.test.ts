import { afterEach, describe, expect, it, vi } from "vitest";

import {
  fetchNodeArtifacts,
  fetchNodeOutputPreview,
  nextPageOffset,
  type OutputPreview,
} from "./node-output";

const page = (extra: Record<string, unknown>): OutputPreview =>
  ({
    ok: true, path: "/o/p.tsv", size_bytes: 1, preview: "h\nr", truncated_bytes: false,
    lines_returned: 2, offset: 0, next_offset: null, ...extra,
  }) as OutputPreview;

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("nextPageOffset", () => {
  it("a next_offset past the current page is the next page", () => {
    expect(nextPageOffset(page({ offset: 0, next_offset: 99 }))).toBe(99);
    expect(nextPageOffset(page({ offset: 99, next_offset: 198 }))).toBe(198);
  });

  it("no next page: null, or one that does not advance (would page forever)", () => {
    expect(nextPageOffset(page({ next_offset: null }))).toBeNull();
    expect(nextPageOffset(page({ offset: 100, next_offset: 100 }))).toBeNull();
    expect(nextPageOffset(page({ offset: 100, next_offset: 40 }))).toBeNull();
    expect(nextPageOffset(page({ next_offset: undefined }))).toBeNull();
    expect(nextPageOffset({ ok: false, error: "x", path: "p" })).toBeNull();
  });
});

describe("fetchNodeOutputPreview", () => {
  it("sends the offset only when it is past the first page", async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify(page({}))));
    vi.stubGlobal("fetch", fetchMock);
    await fetchNodeOutputPreview("n1", "/o/p.tsv", 100);
    await fetchNodeOutputPreview("n1", "/o/p.tsv", 100, { offset: 250 });
    const urls = fetchMock.mock.calls.map((c) => String((c as unknown[])[0]));
    expect(urls[0]).not.toContain("offset=");
    expect(urls[1]).toContain("offset=250");
  });

  it("keeps the backend's reason from a refusal body", async () => {
    vi.stubGlobal("fetch", vi.fn(async () =>
      new Response(JSON.stringify({ ok: false, error: "file does not exist on disk" }), { status: 404 })));
    const p = await fetchNodeOutputPreview("n1", "/o/p.tsv");
    expect(p).toMatchObject({ ok: false, error: "file does not exist on disk" });
  });

  it("gives up after the total time limit instead of hanging", async () => {
    vi.stubGlobal("fetch", vi.fn((_u: string, init?: RequestInit) =>
      new Promise((_res, rej) => {
        init?.signal?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
      })));
    const p = await fetchNodeOutputPreview("n1", "/o/p.tsv", 100, { timeoutMs: 20 });
    expect(p).toMatchObject({ ok: false, kind: "timeout" });
  });

  it("a caller abort rejects (the caller drops the answer)", async () => {
    vi.stubGlobal("fetch", vi.fn((_u: string, init?: RequestInit) =>
      new Promise((_res, rej) => {
        init?.signal?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
      })));
    const ctl = new AbortController();
    const pending = fetchNodeOutputPreview("n1", "/o/p.tsv", 100, { signal: ctl.signal });
    ctl.abort();
    await expect(pending).rejects.toBeTruthy();
  });
});

describe("fetchNodeArtifacts", () => {
  it("returns the declaration, and says why when it cannot be had", async () => {
    const body = { node_id: "n1", origin_node_id: "n0", via: "alias",
      artifacts: [{ path: "/o/a.tsv", type: "prsm_tsv", viewers: [{ id: "table", available: true }] }] };
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(body))));
    const ok = await fetchNodeArtifacts("n1");
    expect(ok.ok && ok.data.via).toBe("alias");
    vi.stubGlobal("fetch", vi.fn(async () => new Response("{}", { status: 404 })));
    expect(await fetchNodeArtifacts("n1")).toEqual({ ok: false, kind: "http" });
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ nope: 1 }))));
    expect(await fetchNodeArtifacts("n1")).toEqual({ ok: false, kind: "format" });
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("offline"); }));
    expect(await fetchNodeArtifacts("n1")).toEqual({ ok: false, kind: "network" });
  });
});

/** Headers arrive at once; the body never does unless the request is aborted. */
function hangingBody(signalOf: () => AbortSignal | undefined) {
  return vi.fn((_u: string, init?: RequestInit) => {
    const sig = init?.signal ?? signalOf();
    return Promise.resolve({
      ok: true, status: 200,
      json: () => new Promise((_res, rej) => {
        sig?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
      }),
    } as unknown as Response);
  });
}

describe("one time limit over headers and body, with the cause told apart", () => {
  it("a body that never arrives times out", async () => {
    vi.stubGlobal("fetch", hangingBody(() => undefined));
    expect(await fetchNodeOutputPreview("n1", "/o/p.tsv", 100, { timeoutMs: 20 }))
      .toMatchObject({ ok: false, kind: "timeout" });
    expect(await fetchNodeArtifacts("n1", { timeoutMs: 20 })).toEqual({ ok: false, kind: "timeout" });
  });

  it("a caller abort while the body is being read rejects", async () => {
    vi.stubGlobal("fetch", hangingBody(() => undefined));
    const ctl = new AbortController();
    const pending = fetchNodeOutputPreview("n1", "/o/p.tsv", 100, { signal: ctl.signal });
    await new Promise((r) => setTimeout(r, 5));
    ctl.abort();
    await expect(pending).rejects.toBeTruthy();
  });

  it("a dropped connection is a network error, not a timeout", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    expect(await fetchNodeOutputPreview("n1", "/o/p.tsv")).toMatchObject({ ok: false, kind: "network" });
  });

  it("a body that is not JSON is a format error", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>oops</html>")));
    expect(await fetchNodeOutputPreview("n1", "/o/p.tsv")).toMatchObject({ ok: false, kind: "format" });
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ unrelated: 1 }))));
    expect(await fetchNodeOutputPreview("n1", "/o/p.tsv")).toMatchObject({ ok: false, kind: "format" });
  });

  it("a 4xx/5xx is an http error carrying the backend's reason when it gave one", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ ok: false, error: "boom" }), { status: 500 })));
    expect(await fetchNodeOutputPreview("n1", "/o/p.tsv")).toMatchObject({ ok: false, kind: "http", status: 500, error: "boom" });
    vi.stubGlobal("fetch", vi.fn(async () => new Response("gateway", { status: 502 })));
    expect(await fetchNodeOutputPreview("n1", "/o/p.tsv")).toMatchObject({ ok: false, kind: "http", status: 502, error: "HTTP 502" });
  });
});
