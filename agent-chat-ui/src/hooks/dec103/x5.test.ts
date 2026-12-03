// X5 (fable-7 recheck): the give-up path (three conflicts) and the exclusions it carries.
//  (a) The real runGraphExclusion over the hook's excludeSamples, the server answering 409 three times with
//      the SAME document (tab A still on m1, nothing excluded). fix6 settles the sent exclusion's `dropped`
//      at the give-up, so runGraphExclusion returns at once — as "changed" (the outcome the UI reads as
//      "the graph now uses another manifest", DecisionPanel.tsx:113 / ExclusionRemedy.tsx:46-48), while the
//      stored tab is still on m1 without the samples. Measures the time and the stored state.
//  (b) Not missed, not over-reported: exclusion #1 (sent, given up) settles as dropped; exclusion #2 on
//      tab D, queued while the flush was running (n > upTo), does not, and the requeued flush writes it.
import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { useGraphDocSync } from "@/hooks/use-graph-doc-sync";
import { runGraphExclusion, withExcluded, type ManifestRef } from "@/lib/run-decision";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
const makeTab = (id: string, over: Record<string, unknown> = {}): GraphTab =>
  ({ tab_id: id, panel: "bottom-up", title: id, origin: "user", steps: [], edges: [], positions: {}, runs: [], selection: [], ...over }) as GraphTab;
const withSamples = (id: string, manifest: string, excluded: string[] = []) =>
  makeTab(id, { samples: { manifest_id: manifest, version: 1, excluded } });
const samplesOf = (d: GraphDocV3 | null, id: string) =>
  (d?.tabs.find((t) => t.tab_id === id) as unknown as { samples?: { manifest_id: string; excluded: string[] } })?.samples;

function backend(opts: { conflicts: number; responseDelayMs: number }) {
  let doc: GraphDocV3 = {
    schema_version: 3, active_tab_id: "A", panel_active: { "bottom-up": "A", "top-down": null },
    tabs: [withSamples("A", "m1"), withSamples("D", "m5")], updated_at: "u1",
  };
  let version = 1;
  let puts = 0;
  const log: string[] = [];
  const t0 = Date.now();
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (!String(input).includes("/graph-docs")) return { ok: false, status: 404, json: async () => ({}) } as Response;
    if (init?.method === "PUT") {
      puts += 1;
      const body = JSON.parse(String(init.body)) as { doc: GraphDocV3; base_version?: number };
      if (opts.responseDelayMs) await sleep(opts.responseDelayMs);
      const desc = `A.excl=${JSON.stringify(samplesOf(body.doc, "A")?.excluded)} D.excl=${JSON.stringify(samplesOf(body.doc, "D")?.excluded)} base=${body.base_version}`;
      if (puts <= opts.conflicts) {
        version += 1; // the other side wrote again; its document is the same as ours was
        log.push(`+${Date.now() - t0}ms PUT ${puts} 409 server=${version} (${desc})`);
        const snap = doc;
        return { ok: false, status: 409, json: async () => ({ ok: false, version, doc: snap }) } as Response;
      }
      doc = { ...body.doc, updated_at: `u${++version}` };
      log.push(`+${Date.now() - t0}ms PUT ${puts} 200 v${version} (${desc})`);
      return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: doc.updated_at, version }) } as Response;
    }
    return { ok: true, json: async () => ({ doc, version }) } as Response;
  }));
  return { log, stored: () => doc, t0 };
}

beforeEach(() => { vi.unstubAllGlobals(); vi.spyOn(console, "warn").mockImplementation(() => {}); });

const runA: ManifestRef = { manifest_id: "m1", version: 1 };
const runD: ManifestRef = { manifest_id: "m5", version: 1 };

describe("X5 giving up after three conflicts", () => {
  it("(a) real runGraphExclusion: what the caller is told when the exclusion is given up with the manifest unchanged", async () => {
    const be = backend({ conflicts: 1000, responseDelayMs: 20 });
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    let outcome: string | null = null;
    let settledAt = 0;
    const started = Date.now();
    act(() => {
      void runGraphExclusion(
        {
          threadId: "t-1", tabId: "A", panel: "bottom-up", budgetMs: 15000,
          exclude: (tabId, samples, r) => {
            const tab = result.current.doc!.tabs.find((t) => t.tab_id === tabId);
            const next = withExcluded((tab as unknown as { samples?: never }).samples, r, samples);
            if (!next.ok) return { outcome: next.outcome };
            return result.current.excludeSamples(tabId, samples, r!);
          },
        },
        ["S7"], runA,
      ).then((o) => { outcome = o; settledAt = Date.now() - started; });
    });
    await waitFor(() => expect(outcome).not.toBeNull(), { timeout: 16000 });
    await act(async () => { await sleep(50); });
    const out = {
      outcome, settledAfterMs: settledAt,
      storedA: samplesOf(be.stored(), "A"), shownA: samplesOf(result.current.doc, "A"),
      saveError: result.current.saveError, log: be.log,
    };
    console.log("[X5a]", JSON.stringify(out, null, 1));
    expect(be.log.filter((l) => / 409 /.test(l)).length, "three conflicts, then the give-up").toBe(3);
    expect(out.storedA, "the stored tab still refers to the run's manifest, nothing excluded").toMatchObject({ manifest_id: "m1", excluded: [] });
    // given up with the manifest unchanged: told at once, and as a failure (the remedy and the retry stay),
    // never as "changed" (which says the graph uses another manifest and removes the remedy)
    expect(out.settledAfterMs).toBeLessThan(5000);
    expect(outcome).toBe("failed");
  }, 20000);

  it("(b) #1 sent and given up settles as dropped; #2 queued during the flush does not and is written", async () => {
    const be = backend({ conflicts: 3, responseDelayMs: 100 });
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    let q1: Promise<{ outcome: string; dropped: Promise<unknown> }> | null = null;
    act(() => { q1 = result.current.excludeSamples("A", ["S7"], runA); });
    const r1 = await q1!;
    let dropped1 = 0;
    void r1.dropped.then(() => { dropped1 += 1; });
    // the flush starts after the 100 ms debounce; PUT 1 answers 409 at ~200 ms, PUT 2 is in flight at ~250 ms
    await sleep(250);
    let q2: Promise<{ outcome: string; dropped: Promise<unknown> }> | null = null;
    act(() => { q2 = result.current.excludeSamples("D", ["S9"], runD); });
    const r2 = await q2!;
    let dropped2 = 0;
    void r2.dropped.then(() => { dropped2 += 1; });
    const queuedAt = be.log.length;
    await sleep(1500);
    await act(async () => { await sleep(0); });
    const out = {
      r1: r1.outcome, r2: r2.outcome, dropped1, dropped2, logLengthWhen2Queued: queuedAt,
      storedA: samplesOf(be.stored(), "A"), storedD: samplesOf(be.stored(), "D"),
      shownA: samplesOf(result.current.doc, "A"), shownD: samplesOf(result.current.doc, "D"),
      saveError: result.current.saveError, log: be.log,
    };
    console.log("[X5b]", JSON.stringify(out, null, 1));
    expect(r1.outcome).toBe("queued");
    expect(r2.outcome).toBe("queued");
    expect(queuedAt, "#2 was queued after the first conflict and before the give-up").toBeGreaterThanOrEqual(1);
    expect(queuedAt).toBeLessThan(3);
    expect(dropped1, "#1 (sent, given up) is reported dropped").toBe(1);
    expect(dropped2, "#2 (queued after the sent one) is not").toBe(0);
    expect(out.storedD, "#2 written by the requeued flush").toMatchObject({ manifest_id: "m5", excluded: ["S9"] });
    expect(out.storedA, "#1 given up: not on the server").toMatchObject({ manifest_id: "m1", excluded: [] });
    expect(out.shownA, "#1 given up: not shown either").toMatchObject({ excluded: [] });
  }, 20000);
});
