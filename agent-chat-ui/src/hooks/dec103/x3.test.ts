// X3 diagnostics for X2: when does a patchTab's setDoc updater (which calls queue -> pendingRef, timer) run?
// (a) plain useState inside an async act: is the updater applied eagerly at call time?
// (b) the hook: does the PUT start (timer armed by queue) while the async act is still running?
// (c) X2's shape without act, with the 409 answered on a macrotask (as a network response is): does the
//     window's own render get in before the 409 is handled, and what does the final write carry?
import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { useGraphDocSync } from "@/hooks/use-graph-doc-sync";

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
const makeTab = (id: string, over: Record<string, unknown> = {}): GraphTab =>
  ({ tab_id: id, panel: "bottom-up", title: id, origin: "user", steps: [], edges: [], positions: {}, runs: [], selection: [], ...over }) as GraphTab;
const withSamples = (id: string, manifest: string) => makeTab(id, { samples: { manifest_id: manifest, version: 1, excluded: [] } });
const samplesOf = (d: GraphDocV3 | null, id: string) =>
  (d?.tabs.find((t) => t.tab_id === id) as unknown as { samples?: { manifest_id: string } })?.samples;
const titleOf = (d: GraphDocV3 | null, id: string) => d?.tabs.find((t) => t.tab_id === id)?.title;
const moveToM2 = (d: GraphDocV3): GraphDocV3 => ({ ...d, tabs: d.tabs.map((t) => (t.tab_id === "A" ? withSamples("A", "m2") : t)) });

function backend(opts: { gateFirst: boolean; responseDelayMs: number }) {
  let doc: GraphDocV3 = {
    schema_version: 3, active_tab_id: "A", panel_active: { "bottom-up": "A", "top-down": null },
    tabs: [withSamples("A", "m1"), makeTab("B")], updated_at: "u1",
  };
  let version = 1;
  let failPuts = 0;
  let failAfterConflict = 0;
  let gated = false;
  let release: () => void = () => {};
  const gate = new Promise<void>((r) => { release = r; });
  const log: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (!String(input).includes("/graph-docs")) return { ok: false, status: 404, json: async () => ({}) } as Response;
    if (init?.method === "PUT") {
      const body = JSON.parse(String(init.body)) as { doc: GraphDocV3; base_version?: number };
      if (opts.gateFirst && !gated) { gated = true; log.push("PUT held"); await gate; log.push("PUT released"); }
      if (opts.responseDelayMs > 0) await sleep(opts.responseDelayMs); // the answer is a later macrotask
      if (failPuts > 0) { failPuts -= 1; log.push(`PUT offline (B=${titleOf(body.doc, "B")} A=${samplesOf(body.doc, "A")?.manifest_id} base=${body.base_version})`); throw new TypeError("offline"); }
      if (body.base_version !== version) {
        log.push(`PUT 409 base=${body.base_version} server=${version} (B=${titleOf(body.doc, "B")} A=${samplesOf(body.doc, "A")?.manifest_id})`);
        if (failAfterConflict) { failPuts = failAfterConflict; failAfterConflict = 0; }
        const snap = doc;
        return { ok: false, status: 409, json: async () => ({ ok: false, version, doc: snap }) } as Response;
      }
      doc = { ...body.doc, updated_at: `u${++version}` };
      log.push(`PUT 200 v${version} base=${body.base_version} stored B=${titleOf(doc, "B")} A=${samplesOf(doc, "A")?.manifest_id}`);
      return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: doc.updated_at, version }) } as Response;
    }
    return { ok: true, json: async () => ({ doc, version }) } as Response;
  }));
  return {
    log,
    stored: () => doc,
    release: () => release(),
    armFailAfterConflict: (n: number) => { failAfterConflict = n; },
    otherWindow: (f: (d: GraphDocV3) => GraphDocV3) => { doc = { ...f(doc), updated_at: `u${++version}` }; log.push(`other window wrote v${version}`); },
  };
}

beforeEach(() => { vi.unstubAllGlobals(); });

describe("X3 a 409 that answers before the local edit's updater has rendered", () => {
  for (const responseDelayMs of [0, 20]) {
    it(`(c) no act around the edit; the 409 answers after ${responseDelayMs} ms; then offline x4`, async () => {
      const be = backend({ gateFirst: true, responseDelayMs });
      const { result } = renderHook(() => useGraphDocSync("t-1"));
      await waitFor(() => expect(result.current.loading).toBe(false));
      act(() => { result.current.patchTab("B", { title: "w1" }); });
      await act(async () => { await sleep(300); }); // w1's PUT is held
      be.otherWindow(moveToM2);
      be.armFailAfterConflict(4);
      // the edit and the release in one synchronous stretch, outside act: React schedules its own render
      result.current.patchTab("B", { title: "w2" });
      be.release();
      await sleep(6500); // 409, then 1 + 3 failing sends (400 + 1200 + 3000 ms), then the requeued flush
      await act(async () => { await sleep(0); });
      const out = {
        shown: { A: samplesOf(result.current.doc, "A")?.manifest_id, B: titleOf(result.current.doc, "B") },
        stored: { A: samplesOf(be.stored(), "A")?.manifest_id, B: titleOf(be.stored(), "B") },
        saveError: result.current.saveError,
        log: be.log,
      };
      console.log(`[X3c delay=${responseDelayMs}]`, JSON.stringify(out, null, 1));
      expect(out.stored, "the stored A after this window's edit of B (A untouched here)").toMatchObject({ A: "m2" });
    }, 20000);
  }
});
