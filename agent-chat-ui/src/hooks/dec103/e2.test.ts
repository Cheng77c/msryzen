// E2 (risks 1, 2, 4, 5): a 409 (server's tab A moved to m2) followed by transport failures until saveError.
// The assertions state what DEC-098 promises (m1 never written back over m2 for an untouched tab A);
// a red line here is the defect. The control does the same without any exclusion (is the hole pre-existing?).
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
const baseDoc = (): GraphDocV3 => ({
  schema_version: 3, active_tab_id: "A", panel_active: { "bottom-up": "A", "top-down": null },
  tabs: [withSamples("A", "m1"), makeTab("B")], updated_at: "u1",
});
const samplesOf = (d: GraphDocV3 | null, id: string) =>
  (d?.tabs.find((t) => t.tab_id === id) as unknown as { samples?: { manifest_id: string; excluded: string[] } })?.samples;
const moveToM2 = (d: GraphDocV3): GraphDocV3 => ({ ...d, tabs: d.tabs.map((t) => (t.tab_id === "A" ? withSamples("A", "m2") : t)) });

function backend() {
  let doc = baseDoc();
  let version = 1;
  let failPuts = 0;
  let failAfterConflict = 0;
  let switchOnPrecheck: ((d: GraphDocV3) => GraphDocV3) | null = null;
  const log: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (!String(input).includes("/graph-docs")) return { ok: false, status: 404, json: async () => ({}) } as Response;
    if (init?.method === "PUT") {
      const body = JSON.parse(String(init.body)) as { doc: GraphDocV3; base_version?: number };
      if (failPuts > 0) { failPuts--; log.push(`PUT offline (A=${samplesOf(body.doc, "A")?.manifest_id})`); throw new TypeError("offline"); }
      if (body.base_version !== version) {
        log.push(`PUT 409 base=${body.base_version} server=${version} (sent A=${samplesOf(body.doc, "A")?.manifest_id})`);
        if (failAfterConflict) { failPuts = failAfterConflict; failAfterConflict = 0; }
        const snap = doc;
        return { ok: false, status: 409, json: async () => ({ ok: false, version, doc: snap }) } as Response;
      }
      doc = { ...body.doc, updated_at: `u${++version}` };
      log.push(`PUT 200 v${version} stored A=${JSON.stringify(samplesOf(doc, "A"))}`);
      return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: doc.updated_at, version }) } as Response;
    }
    const snap = doc;
    if (init?.signal && switchOnPrecheck) {
      // the exclusion's own pre-check reads m1; the agent's switch to m2 lands right after it
      doc = { ...switchOnPrecheck(doc), updated_at: `u${++version}` };
      switchOnPrecheck = null;
      log.push(`server switched A to m2 (v${version}) right after the pre-check read m1`);
    }
    return { ok: true, json: async () => ({ doc: snap, version: snap === doc ? version : version - 1 }) } as Response;
  }));
  return {
    log,
    stored: () => doc,
    otherWindow: (f: (d: GraphDocV3) => GraphDocV3) => { doc = { ...f(doc), updated_at: `u${++version}` }; log.push(`other window wrote v${version}`); },
    armFailAfterConflict: (n: number) => { failAfterConflict = n; },
    armSwitchOnPrecheck: (f: (d: GraphDocV3) => GraphDocV3) => { switchOnPrecheck = f; },
  };
}

beforeEach(() => { vi.unstubAllGlobals(); });

const run: ManifestRef = { manifest_id: "m1", version: 1 };

describe("E2 409 then offline until saveError", () => {
  it("with the exclusion (real runGraphExclusion + the hook's excludeSamples)", async () => {
    const be = backend();
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.armSwitchOnPrecheck(moveToM2);
    be.armFailAfterConflict(4); // 1 send + 3 backoff retries = saveError
    let outcome: string | null = null;
    await act(async () => {
      void runGraphExclusion(
        {
          threadId: "t-1", tabId: "A", panel: "bottom-up", budgetMs: 15000,
          exclude: (tabId, samples, r) => {
            const tab = result.current.doc!.tabs.find((t) => t.tab_id === tabId);
            const next = withExcluded((tab as unknown as { samples?: never }).samples, r, samples);
            if (!next.ok) return { outcome: next.outcome };
            result.current.excludeSamples(tabId, samples, r!);
            return { outcome: "queued" };
          },
        },
        ["S7"], run,
      ).then((o) => { outcome = o; });
      await sleep(6500);
    });
    // inside an async act React applies the exclusion's update when the act ends: the save starts then.
    // P5-W2 (R1-N11): the first successful poll after FAILED retries once by itself, so the save may
    // already be back to clean here; what is waited for is the four failed sends.
    await waitFor(() => expect(be.log.filter((l) => l.startsWith("PUT offline")).length).toBe(4), { timeout: 15000 });
    const s1 = {
      readBack: outcome, saveError: result.current.saveError,
      localA: samplesOf(result.current.doc, "A"), storedA: samplesOf(be.stored(), "A"),
    };
    // the designed recovery: "retry save"
    await act(async () => { await result.current.retrySave(); await sleep(300); });
    expect(be.log.some((l) => l.startsWith("PUT 200")), "retry save really wrote").toBe(true);
    const s2 = { saveError: result.current.saveError, localA: samplesOf(result.current.doc, "A"), storedA: samplesOf(be.stored(), "A") };
    await act(async () => { await sleep(2600); }); // one poll at least
    const s3 = { localA_afterPoll: samplesOf(result.current.doc, "A"), storedA: samplesOf(be.stored(), "A") };
    // any later edit of another tab
    act(() => { result.current.patchTab("B", { title: "later" }); });
    await act(async () => { await sleep(500); });
    const s4 = { storedA_afterEditOfB: samplesOf(be.stored(), "A"), localA: samplesOf(result.current.doc, "A") };
    console.log("[E2-excl]", JSON.stringify({ s1, s2, s3, s4, log: be.log }, null, 1));
    expect.soft(s1.localA, "local view after the 409 told us A is m2").toMatchObject({ manifest_id: "m2" });
    expect.soft(s3.localA_afterPoll, "local view after retrySave + a poll").toMatchObject({ manifest_id: "m2" });
    expect(s4.storedA_afterEditOfB, "stored A after an edit of B (A untouched)").toMatchObject({ manifest_id: "m2", excluded: [] });
  }, 30000);

  it("control: no exclusion at all, same 409 + offline, then an edit of B", async () => {
    const be = backend();
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow(moveToM2);
    be.armFailAfterConflict(4);
    act(() => { result.current.patchTab("B", { title: "mine" }); });
    await act(async () => { await sleep(6000); });
    const s1 = { saveError: result.current.saveError, localA: samplesOf(result.current.doc, "A"), storedA: samplesOf(be.stored(), "A") };
    act(() => { result.current.patchTab("B", { title: "mine again" }); });
    await act(async () => { await sleep(500); });
    const s2 = { storedA_afterEditOfB: samplesOf(be.stored(), "A") };
    console.log("[E2-control]", JSON.stringify({ s1, s2, log: be.log }, null, 1));
    expect(s2.storedA_afterEditOfB, "stored A after an edit of B (A untouched, no exclusion)").toMatchObject({ manifest_id: "m2" });
  }, 30000);
});
