// E3 (risks 1, 5): two document instances (W1, W2) on one in-memory server.
// W2 moves tab A to m2. W1 has an edit of B in flight and queues the exclusion of S7 on m1 meanwhile; W1 then
// loses three conflicts in a row (somebody keeps writing tab C) and takes the "server's document" branch.
// Assertions state DEC-098's promise (m1 never written back over m2; W2's change survives).
import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { useGraphDocSync } from "@/hooks/use-graph-doc-sync";
import { withExcluded } from "@/lib/run-decision";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
const makeTab = (id: string, over: Record<string, unknown> = {}): GraphTab =>
  ({ tab_id: id, panel: "bottom-up", title: id, origin: "user", steps: [], edges: [], positions: {}, runs: [], selection: [], ...over }) as GraphTab;
const sm = (manifest: string, excluded: string[] = []) => ({ manifest_id: manifest, version: 1, excluded });
const samplesOf = (d: GraphDocV3 | null, id: string) =>
  (d?.tabs.find((t) => t.tab_id === id) as unknown as { samples?: { manifest_id: string; excluded: string[] } })?.samples;
const titleOf = (d: GraphDocV3 | null, id: string) => d?.tabs.find((t) => t.tab_id === id)?.title;

beforeEach(() => { vi.unstubAllGlobals(); });

describe("E3 two windows, W1 gives up after three conflicts with an exclusion queued in flight", () => {
  it("W1's queued edit is sent as it was", async () => {
    let doc: GraphDocV3 = {
      schema_version: 3, active_tab_id: "A", panel_active: { "bottom-up": "A", "top-down": null },
      tabs: [makeTab("A", { samples: sm("m1") }), makeTab("B"), makeTab("C")], updated_at: "u1",
    };
    let version = 1;
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    let gated = false;
    let storm = 0;
    const log: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (!String(input).includes("/graph-docs")) return { ok: false, status: 404, json: async () => ({}) } as Response;
      if (init?.method === "PUT") {
        const body = JSON.parse(String(init.body)) as { doc: GraphDocV3; base_version?: number };
        const fromW1 = titleOf(body.doc, "B") === "w1";
        if (fromW1 && !gated) { gated = true; await gate; }
        if (fromW1 && storm > 0) {
          storm--;
          doc = { ...doc, tabs: doc.tabs.map((t) => (t.tab_id === "C" ? { ...t, title: `C-agent-${3 - storm}` } : t)), updated_at: `u${++version}` };
          log.push(`agent wrote C (v${version})`);
        }
        if (body.base_version !== version) {
          log.push(`${fromW1 ? "W1" : "W2"} PUT 409 base=${body.base_version} server=${version}`);
          const snap = doc;
          return { ok: false, status: 409, json: async () => ({ ok: false, version, doc: snap }) } as Response;
        }
        doc = { ...body.doc, updated_at: `u${++version}` };
        log.push(`${fromW1 ? "W1" : "W2"} PUT 200 v${version} A=${JSON.stringify(samplesOf(doc, "A"))} C=${titleOf(doc, "C")}`);
        return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: doc.updated_at, version }) } as Response;
      }
      return { ok: true, json: async () => ({ doc, version }) } as Response;
    }));

    const w1 = renderHook(() => useGraphDocSync("t-1"));
    const w2 = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(w1.result.current.loading).toBe(false));
    await waitFor(() => expect(w2.result.current.loading).toBe(false));

    act(() => { w1.result.current.patchTab("B", { title: "w1" }); });
    await act(async () => { await sleep(300); }); // W1's PUT is now held
    act(() => { w2.result.current.patchTab("A", { samples: sm("m2") } as never); });
    await act(async () => { await sleep(300); }); // W2's write lands: A is m2 on the server
    // W1 still shows m1 (its poll is blocked while its own write is in flight): the caller's check passes
    const local = samplesOf(w1.result.current.doc, "A");
    const check = withExcluded(local as never, { manifest_id: "m1", version: 1 }, ["S7"]);
    act(() => { if (check.ok) w1.result.current.excludeSamples("A", ["S7"], { manifest_id: "m1", version: 1 }); });
    storm = 3;
    await act(async () => { release(); await sleep(1200); });
    const afterW1 = { stored: { A: samplesOf(doc, "A"), C: titleOf(doc, "C") }, w1Local: { A: samplesOf(w1.result.current.doc, "A"), C: titleOf(w1.result.current.doc, "C") } };
    await act(async () => { await sleep(2600); }); // W2 polls
    const afterPoll = { w2Local: { A: samplesOf(w2.result.current.doc, "A"), C: titleOf(w2.result.current.doc, "C") }, w1Local: { A: samplesOf(w1.result.current.doc, "A") } };
    console.log("[E3]", JSON.stringify({ checkOk: check.ok, afterW1, afterPoll, log }, null, 1));
    expect.soft(afterW1.stored.C, "the agent's writes of C survive").toBe("C-agent-3");
    expect(afterW1.stored.A, "stored A (W2 moved it to m2; W1 never touched A)").toMatchObject({ manifest_id: "m2", excluded: [] });
  }, 30000);
});
