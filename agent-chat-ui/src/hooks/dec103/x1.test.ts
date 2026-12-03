// X1 (recheck Q4): the agent's new tab G is discovered through a 409 (not through a poll). Before DEC-103 the
// local document was not merged at 409 time, so at the 200 `docRef.current` still lacked G and the notice was
// raised. Now the 409 merges G into the local document at once; if React renders before the retry PUT answers
// (any real round trip), `seen` already holds G and no notice is raised. Two runs: the retry answers in a
// microtask (as the existing test's mock does) and after a 30 ms round trip. Runs outside `act` on purpose.
import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { useGraphDocSync } from "@/hooks/use-graph-doc-sync";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
const makeTab = (id: string, over: Record<string, unknown> = {}): GraphTab =>
  ({ tab_id: id, panel: "bottom-up", title: id, origin: "user", steps: [], edges: [], positions: {}, runs: [], selection: [], ...over }) as GraphTab;

function backend(retryDelayMs: number) {
  let doc: GraphDocV3 = {
    schema_version: 3, active_tab_id: "A", panel_active: { "bottom-up": "A", "top-down": null },
    tabs: [makeTab("A")], updated_at: "u1",
  };
  let version = 1;
  let puts = 0;
  const log: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (!String(input).includes("/graph-docs")) return { ok: false, status: 404, json: async () => ({}) } as Response;
    if (init?.method === "PUT") {
      puts += 1;
      const body = JSON.parse(String(init.body)) as { doc: GraphDocV3; base_version?: number };
      if (puts > 1 && retryDelayMs > 0) await sleep(retryDelayMs); // the retry takes a round trip
      if (body.base_version !== version) {
        log.push(`PUT 409 base=${body.base_version} server=${version}`);
        const snap = doc;
        return { ok: false, status: 409, json: async () => ({ ok: false, version, doc: snap }) } as Response;
      }
      doc = { ...body.doc, updated_at: `u${++version}` };
      log.push(`PUT 200 v${version} tabs=${doc.tabs.map((t) => t.tab_id).join(",")} agent_tab_id=${(doc as { agent_tab_id?: string }).agent_tab_id}`);
      return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: doc.updated_at, version }) } as Response;
    }
    return { ok: true, json: async () => ({ doc, version }) } as Response;
  }));
  return {
    log,
    stored: () => doc,
    otherWindow: (f: (d: GraphDocV3) => GraphDocV3) => { doc = { ...f(doc), updated_at: `u${++version}` }; log.push(`other window wrote v${version}`); },
  };
}
const addG = (d: GraphDocV3): GraphDocV3 =>
  ({ ...d, agent_tab_id: "G", tabs: [...d.tabs, makeTab("G", { title: "agent", origin: "agent" })] }) as GraphDocV3;

beforeEach(() => { vi.unstubAllGlobals(); });

describe("X1 the agent's new tab found through a 409", () => {
  for (const delay of [0, 30]) {
    it(`retry PUT answers after ${delay} ms`, async () => {
      const be = backend(delay);
      const { result } = renderHook(() => useGraphDocSync("t-1"));
      await waitFor(() => expect(result.current.loading).toBe(false));
      be.otherWindow(addG);
      act(() => { result.current.patchTab("A", { title: "mine" }); });
      // not inside act: React renders on its own schedule, as in the browser
      await sleep(delay + 700);
      await act(async () => { await sleep(0); });
      const out = { notice: result.current.agentNotice, tabs: result.current.tabs.map((t) => t.tab_id), log: be.log };
      console.log(`[X1 delay=${delay}]`, JSON.stringify(out));
      expect(be.stored().tabs.map((t) => t.tab_id)).toEqual(["A", "G"]);
      expect(result.current.tabs.map((t) => t.tab_id)).toEqual(["A", "G"]);
      expect(result.current.agentNotice).toEqual({ tabId: "G", title: "agent" });
    }, 15000);
  }
});
