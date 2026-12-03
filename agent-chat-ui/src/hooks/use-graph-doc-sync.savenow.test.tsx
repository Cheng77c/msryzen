import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, renderHook, waitFor } from "@testing-library/react";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { useGraphDocSync } from "./use-graph-doc-sync";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

const tab = (id: string): GraphTab => ({
  tab_id: id, panel: "bottom-up", title: "Untitled-1", origin: "user",
  steps: [], edges: [], positions: {}, runs: [], selection: [],
});
const doc = (): GraphDocV3 => ({
  schema_version: 3, active_tab_id: "A", panel_active: { "top-down": null, "bottom-up": "A" }, tabs: [tab("A")],
});

/** GET serves the document; every PUT is answered by `onPut` (counted). */
function backend(onPut: () => Promise<Response>) {
  const state = { puts: 0 };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (!String(input).includes("/graph-docs")) return { ok: false, status: 404, json: async () => ({}) } as Response;
    if (init?.method === "PUT") { state.puts += 1; return onPut(); }
    return { ok: true, json: async () => ({ doc: doc(), version: 1 }) } as Response;
  }));
  return state;
}

afterEach(() => { cleanup(); vi.useRealTimers(); });

describe("saveNow — what a run may rely on", () => {
  it("fails when three conflicts in a row made the flush drop the local edit", async () => {
    // someone writes continuously: every PUT is a 409 carrying the server's own document
    backend(async () => ({ ok: false, status: 409, json: async () => ({ ok: false, version: 9, doc: doc() }) }) as Response);
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => { result.current.patchTab("A", { title: "excluded-something" }); });
    let saved: Awaited<ReturnType<typeof result.current.saveNow>> | undefined;
    await act(async () => { saved = await result.current.saveNow(); });
    expect(saved?.ok).toBe(false);
    expect(saved?.dropped).toBe(true);
  }, 20000);

  it("a PUT that hangs makes it fail at the limit instead of waiting for the PUT", async () => {
    const be = backend(() => new Promise<Response>(() => {}));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    vi.useFakeTimers({ shouldAdvanceTime: true });
    act(() => { result.current.patchTab("A", { title: "x" }); });
    let saved: Awaited<ReturnType<typeof result.current.saveNow>> | undefined;
    let done = false;
    const p = result.current.saveNow().then((r) => { saved = r; done = true; });
    await act(async () => { await vi.advanceTimersByTimeAsync(16000); });
    await p;
    expect(done).toBe(true);
    expect(saved?.ok).toBe(false);
    // P5-W2 (E-P11): every request has its own 15 s limit, so the hung PUT may have been sent once more
    expect(be.puts).toBeLessThanOrEqual(2);
  }, 20000);

  it("does not start a second round of retries after the flush it waited for failed", async () => {
    let healthy = false; // the backend recovers at the end, so the unmount flush does not retry into the next test
    const be = backend(async () => (healthy
      ? ({ ok: true, status: 200, json: async () => ({ ok: true, updated_at: "u", version: 2 }) } as Response)
      : ({ ok: false, status: 500, json: async () => ({}) } as Response)));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => { result.current.patchTab("A", { title: "x" }); });
    await act(async () => { await sleep(150); }); // the debounced flush is under way
    let saved: Awaited<ReturnType<typeof result.current.saveNow>> | undefined;
    await act(async () => { saved = await result.current.saveNow(); });
    expect(saved?.ok).toBe(false);
    expect(be.puts).toBe(4); // one flush: the first try and its three backoff retries
    healthy = true;
  }, 20000);
});

// The run's last check: the stored graph is read again and compared with the screen.
const withSamples = (excluded: string[]): GraphDocV3 => ({
  ...doc(),
  tabs: [{ ...tab("A"), samples: { manifest_id: "m", version: 1, excluded } } as GraphTab],
});
const excludedOf = (d: GraphDocV3 | null | undefined) => (d?.tabs[0]?.samples?.excluded ?? []).slice().sort();

describe("verifyStored — what is stored must be what is on screen", () => {
  it("a save that lost its edit without any document to adopt: the second run is still refused", async () => {
    // every PUT is a 409 that carries no document, so the edit is dropped and the screen keeps it
    const server = withSamples([]);
    vi.stubGlobal("fetch", vi.fn(async (_u: RequestInfo | URL, init?: RequestInit) =>
      init?.method === "PUT"
        ? ({ ok: false, status: 409, json: async () => ({ ok: false, version: 3 }) } as Response)
        : ({ ok: true, json: async () => ({ doc: server, version: 3 }) } as Response)));
    const { result } = renderHook(() => useGraphDocSync("t-v1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => { result.current.patchTab("A", { samples: { manifest_id: "m", version: 1, excluded: ["N01"] } }); });
    let first: Awaited<ReturnType<typeof result.current.saveNow>> | undefined;
    await act(async () => { first = await result.current.saveNow(); });
    expect(first?.ok).toBe(false);
    // clicking run again: the save is FAILED (design 2.4), so saveNow answers "not stored" at once ...
    let second: Awaited<ReturnType<typeof result.current.saveNow>> | undefined;
    await act(async () => { second = await result.current.saveNow(); });
    expect(second?.ok).toBe(false);
    // ... and the screen already shows the stored graph (the dropped edit is not left on screen)
    let checked: Awaited<ReturnType<typeof result.current.verifyStored>> | undefined;
    await act(async () => { checked = await result.current.verifyStored("A"); });
    expect(excludedOf(result.current.doc)).toEqual([]);
    expect(checked?.adopted).toBe(false);
  }, 20000);

  it("a newer edit during the lost conflict rounds: the screen is not left on the server's old draft", async () => {
    let stored = withSamples([]);
    let puts = 0;
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    vi.stubGlobal("fetch", vi.fn(async (_u: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "PUT") {
        puts += 1;
        if (puts === 1) await gate;
        if (puts <= 3) return { ok: false, status: 409, json: async () => ({ ok: false, version: 5, doc: stored }) } as Response;
        stored = JSON.parse(String(init.body)).doc as GraphDocV3;
        return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: "u", version: 6 }) } as Response;
      }
      return { ok: true, json: async () => ({ doc: stored, version: 6 }) } as Response;
    }));
    const { result } = renderHook(() => useGraphDocSync("t-v2"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => { result.current.patchTab("A", { samples: { manifest_id: "m", version: 1, excluded: ["N01"] } }); });
    await act(async () => { await sleep(150); }); // the first PUT is in flight
    act(() => { result.current.patchTab("A", { samples: { manifest_id: "m", version: 1, excluded: ["N01", "N02"] } }); });
    let waited: Awaited<ReturnType<typeof result.current.saveNow>> | undefined;
    await act(async () => {
      const p = result.current.saveNow();
      await sleep(150);
      release();
      waited = await p;
      await sleep(300);
    });
    // the later edit was stored by a later write, so the dropped one no longer counts against this wait
    expect(waited?.ok).toBe(true);
    expect(waited?.dropped).toBe(false);
    expect(excludedOf(stored)).toEqual(["N01", "N02"]); // the later edit did reach the server
    // (DEC-103) the edit queued after the given-up one is played onto the server's document and kept: the
    // screen holds what the later write stored, and nothing is left for verifyStored to correct
    expect(excludedOf(result.current.doc)).toEqual(["N01", "N02"]);
    let checked: Awaited<ReturnType<typeof result.current.verifyStored>> | undefined;
    await act(async () => { checked = await result.current.verifyStored("A"); });
    expect(checked?.ok).toBe(true);
    expect(checked?.adopted).toBe(false);
    expect(excludedOf(result.current.doc)).toEqual(["N01", "N02"]);
  }, 20000);
});

describe("verifyStored — it only reads", () => {
  const twoTabs = (titleB: string): GraphDocV3 => ({
    ...doc(),
    tabs: [{ ...tab("A"), samples: { manifest_id: "m", version: 1, excluded: ["N01"] } } as GraphTab, { ...tab("B"), title: titleB }],
  });

  it("another window changed tab B, tab A's samples agree: the next write still goes through the 409 merge", async () => {
    let stored = twoTabs("B-old");
    let version = 1;
    const bases: unknown[] = [];
    vi.stubGlobal("fetch", vi.fn(async (_u: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "PUT") {
        const body = JSON.parse(String(init.body)) as { doc: GraphDocV3; base_version?: number };
        bases.push(body.base_version);
        if (body.base_version !== version) return { ok: false, status: 409, json: async () => ({ ok: false, version, doc: stored }) } as Response;
        stored = body.doc; version += 1;
        return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: `u${version}`, version }) } as Response;
      }
      return { ok: true, json: async () => ({ doc: stored, version }) } as Response;
    }));
    const { result } = renderHook(() => useGraphDocSync("t-w1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    stored = twoTabs("B-from-the-other-window"); version = 2; // lands without this window knowing
    let checked: Awaited<ReturnType<typeof result.current.verifyStored>> | undefined;
    await act(async () => { checked = await result.current.verifyStored("A"); });
    expect(checked).toMatchObject({ ok: true, version: 2 });
    act(() => { result.current.patchTab("A", { title: "edited-here" }); });
    await act(async () => { await sleep(500); });
    expect(bases[0]).toBe(1); // based on what this window holds, so the server answers 409 and merges
    expect(stored.tabs.find((t) => t.tab_id === "B")?.title).toBe("B-from-the-other-window");
    expect(stored.tabs.find((t) => t.tab_id === "A")?.title).toBe("edited-here");
  }, 20000);

  it("a snapshot that arrives after a newer edit was saved is dropped, the screen keeps the new content", async () => {
    let stored = withSamples([]);
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    let gets = 0;
    vi.stubGlobal("fetch", vi.fn(async (_u: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "PUT") {
        stored = JSON.parse(String(init.body)).doc as GraphDocV3;
        return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: "u", version: 2 }) } as Response;
      }
      gets += 1;
      const snapshot = stored; // read now, answered late
      if (gets === 2) await gate;
      return { ok: true, json: async () => ({ doc: snapshot, version: 1 }) } as Response;
    }));
    const { result } = renderHook(() => useGraphDocSync("t-w2"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    let checked: Awaited<ReturnType<typeof result.current.verifyStored>> | undefined;
    let p: Promise<void> = Promise.resolve();
    act(() => { p = result.current.verifyStored("A").then((r) => { checked = r; }); });
    act(() => { result.current.patchTab("A", { samples: { manifest_id: "m", version: 1, excluded: ["N09"] } }); });
    await act(async () => { await sleep(400); release(); await p; });
    expect(excludedOf(stored)).toEqual(["N09"]);
    expect(checked?.ok).toBe(false);
    expect(checked?.adopted).toBe(false);
    expect(excludedOf(result.current.doc)).toEqual(["N09"]);
  }, 20000);
});
