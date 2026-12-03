// P5-W2 — the old whole-document PUT stays as the fallback for a backend without PATCH /graph-docs
// (405), and the queue replay agrees with the old rebaseOnServer under the DEC-103 reading
// (design 2.6: "旧 PUT 路径对照", same random-equivalence approach as dec103/e1).
import { act, cleanup } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { rebaseOnServer, tabKeyOf, type GraphDocV3, type GraphPanel, type GraphTab, type PendingOps } from "@/lib/graph-doc";
import { FIELD_GROUPS, GROUPS, replayOps, type QueuedOp } from "@/lib/graph-doc-ops";
import { canon, fakeServer, mkDoc, mkTab } from "./fake-server";
import { mount } from "./harness";

beforeEach(() => vi.unstubAllGlobals());
afterEach(() => cleanup());

describe("a backend without PATCH", () => {
  it("is written with the versioned PUT, and asked with PATCH only once", async () => {
    const s = fakeServer(mkDoc([mkTab("A"), mkTab("B")]), { patch: false });
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(300);
    act(() => h.result.current.patchTab("B", { title: "b1" }));
    await h.flushed(300);
    expect(s.patches()).toHaveLength(1);
    expect(s.patches()[0].status).toBe(405);
    expect(s.puts().map((p) => p.status)).toEqual([200, 200]);
    expect(s.puts()[0].body.base_version).toBe(1);
    expect(s.tab("A")?.title).toBe("a1");
    expect(s.tab("B")?.title).toBe("b1");
  });

  it("on 409 merges the server's document and retries, keeping the agent's new tab and the local edit", async () => {
    const s = fakeServer(mkDoc([mkTab("A")]), { patch: false });
    const h = await mount(s);
    s.write((d) => { d.tabs.push(mkTab("AG", { origin: "agent" })); });
    act(() => h.result.current.patchTab("A", { title: "mine" }));
    await h.flushed(400);
    expect(s.puts().map((p) => p.status)).toEqual([409, 200]);
    expect(s.tab("A")?.title).toBe("mine");
    expect(s.tab("AG")).toBeTruthy();
  });

  it("never writes the window's selection or active tab into the document", async () => {
    const s = fakeServer(mkDoc([mkTab("A", { steps: [{ step_id: "s", tool: "t" }] }), mkTab("B")]), { patch: false });
    const h = await mount(s);
    act(() => h.result.current.setActiveTabId("B"));
    act(() => h.result.current.patchTab("A", { selection: ["s"], title: "a1" }));
    await h.flushed(300);
    const sent = s.puts()[0].body.doc as GraphDocV3;
    expect(sent.active_tab_id).toBe("A");
    expect(sent.tabs[0].selection).toEqual([]);
  });
});

// ── replay ≡ rebaseOnServer when the queue names every content field of an edited tab ─────────

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
const IDS = ["A", "B", "C", "D"];
const PANELS: GraphPanel[] = ["bottom-up", "top-down"];
const MAN = [{ manifest_id: "m1", version: 1 }, { manifest_id: "m2", version: 1 }];

function gen(seed: number) {
  const r = rng(seed);
  const pick = <T,>(a: readonly T[]) => a[Math.floor(r() * a.length)];
  const tab = (id: string, panel: GraphPanel, side: string): GraphTab => {
    const t = mkTab(id, { panel, title: `${side}${Math.floor(r() * 3)}`, raw_paths: [`/${side}`], positions: { p: { x: r() < 0.5 ? 1 : 2, y: 0 } } });
    if (r() < 0.3) t.closed_at = "2026-10-01T00:00:00Z";
    if (r() < 0.6) (t as GraphTab & { samples: unknown }).samples = { ...pick(MAN), excluded: r() < 0.5 ? [] : ["S1"] };
    return t;
  };
  const server = mkDoc([]);
  for (const id of IDS) for (const p of PANELS) if (r() < 0.5) server.tabs.push(tab(id, p, "S"));
  const local: GraphDocV3 = { ...server, tabs: server.tabs.map((t) => ({ ...t })) };
  const queue: QueuedOp[] = [];
  let n = 0;
  const touched = new Set<string>();
  for (let i = 0; i < local.tabs.length; i++) {
    if (r() < 0.4) {
      const t = local.tabs[i];
      const edited = tab(t.tab_id, t.panel, "L");
      // only the content fields change; the rest of the tab is the server's
      const next = { ...t } as Record<string, unknown>;
      for (const g of GROUPS) for (const f of FIELD_GROUPS[g]) {
        next[f] = (edited as Record<string, unknown>)[f] ?? null;
      }
      local.tabs[i] = next as GraphTab;
      touched.add(tabKeyOf(t.panel, t.tab_id));
      for (const g of GROUPS) {
        const fields = Object.fromEntries(FIELD_GROUPS[g].map((f) => [f, next[f]]));
        queue.push({ kind: "set", n: ++n, panel: t.panel, tab_id: t.tab_id, group: g, fields });
      }
    }
  }
  if (r() < 0.5) {
    const t = tab("N", pick(PANELS), "L");
    delete t.closed_at;
    local.tabs.push(t);
    touched.add(tabKeyOf(t.panel, "N"));
    queue.push({ kind: "create", n: ++n, panel: t.panel, tab_id: "N", tab: t });
  }
  const lifecycle: PendingOps["lifecycle"][number][] = [];
  for (let i = 0; i < Math.floor(r() * 3); i++) {
    const op = { kind: (r() < 0.5 ? "close" : "reopen") as "close" | "reopen", panel: pick(PANELS), tab_id: pick(IDS), at: "2026-10-09T00:00:00Z" };
    lifecycle.push(op);
    queue.push({ ...op, n: ++n });
  }
  const exclusions = [];
  for (let i = 0; i < Math.floor(r() * 3); i++) {
    const e = { n: ++n, panel: pick(PANELS), tab_id: pick(IDS), samples: ["S7"], run: pick(MAN) };
    if (touched.has(tabKeyOf(e.panel, e.tab_id))) continue; // an edited tab's samples already hold it (DEC-054 item 3)
    exclusions.push(e);
    queue.push({ kind: "exclude", ...e });
  }
  return { server, local, queue, ops: { lifecycle, touched, exclusions } as PendingOps };
}

describe("replayOps against rebaseOnServer", () => {
  it("agree on every tab for 3000 random documents", () => {
    const strip = (d: GraphDocV3) => canon(d.tabs.map((t) => ({ ...t, updated_at: undefined })));
    for (let seed = 1; seed <= 3000; seed++) {
      const { server, local, queue, ops } = gen(seed);
      const a = replayOps(server, queue);
      const b = rebaseOnServer(local, server, ops);
      expect(strip(a), `seed ${seed}`).toBe(strip(b));
    }
  });
});
