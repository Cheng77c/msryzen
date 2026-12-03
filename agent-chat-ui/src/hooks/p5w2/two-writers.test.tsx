// P5-W2 — two windows writing one thread's document, random operation sequences (design 2.6:
// "随机操作序列的两写者模拟"). Each seed drives windows A and B against one fake server with
// lost answers and 503s mixed in, then drains both and checks:
//   1. both windows converge on the server's document;
//   2. no edit is lost silently: a window's last value of a field is on the server, or the server
//      applied it at some point (and a later writer that had seen it replaced it), or that window
//      was told (a notice for that tab);
//   3. an op_id never comes back with other content;
//   4. disjoint mode (each window owns its own (tab, group) cells): nothing is reported and every
//      window's last value is on the server.
import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { FLUSH_RETRY_DELAYS_MS, useGraphDocSync } from "@/hooks/use-graph-doc-sync";
import { canon, fakeServer, mkDoc, mkTab } from "./fake-server";
import { settle } from "./harness";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

const FIELDS = { meta: "title", inputs: "raw_paths", graph: "positions" } as const;
type G = keyof typeof FIELDS;
const val = (g: G, v: string) => (g === "meta" ? v : g === "inputs" ? [v] : { n: { x: v.length, y: 0, tag: v } });

let saved: number[];
beforeEach(() => {
  vi.unstubAllGlobals();
  saved = [...FLUSH_RETRY_DELAYS_MS];
  FLUSH_RETRY_DELAYS_MS.splice(0, 3, 15, 30, 45);
});
afterEach(() => {
  cleanup();
  FLUSH_RETRY_DELAYS_MS.splice(0, 3, ...saved);
});

async function run(seed: number, disjoint: boolean) {
  const r = rng(seed);
  const s = fakeServer(mkDoc([mkTab("T1"), mkTab("T2"), mkTab("T3")]));
  let fault: string | null = null;
  s.state.fault = () => {
    const f = fault;
    fault = null;
    return f as never;
  };
  s.install();
  const notices: Record<string, Array<{ kind: string; tabId: string }>> = { A: [], B: [] };
  const mk = (w: "A" | "B") => {
    let n = 0;
    const h = renderHook(({ k }: { k: number }) => {
      const x = useGraphDocSync("t-1", k);
      if (x.notice && notices[w].at(-1) !== x.notice) notices[w].push(x.notice);
      return x;
    }, { initialProps: { k: 0 } });
    return { h, poll: () => h.rerender({ k: ++n }) };
  };
  const win = { A: mk("A"), B: mk("B") };
  await waitFor(() => expect(win.A.h.result.current.loading || win.B.h.result.current.loading).toBe(false));
  // last value each window gave each (tab, field)
  const last: Record<string, Map<string, unknown>> = { A: new Map(), B: new Map() };
  const owns = (w: "A" | "B", tab: string, g: G) => {
    if (!disjoint) return true;
    const cells: Record<string, string[]> = { A: ["T1 meta", "T1 inputs", "T2 graph", "T3 meta"], B: ["T1 graph", "T2 meta", "T2 inputs", "T3 inputs"] };
    return cells[w].includes(`${tab} ${g}`);
  };
  let k = 0;
  for (let step = 0; step < 14; step++) {
    const w = r() < 0.5 ? "A" : "B";
    const h = win[w].h;
    const x = r();
    if (x < 0.6) {
      const tab = ["T1", "T2", "T3"][Math.floor(r() * 3)];
      const g = (["meta", "inputs", "graph"] as G[])[Math.floor(r() * 3)];
      if (!owns(w, tab, g)) continue;
      if (!h.result.current.tabs.some((t) => t.tab_id === tab)) continue;
      const v = `${w}${seed}-${++k}`;
      act(() => h.result.current.patchTab(tab, { [FIELDS[g]]: val(g, v) } as never));
      last[w].set(`${tab} ${FIELDS[g]}`, val(g, v));
    } else if (x < 0.68 && !disjoint) {
      act(() => h.result.current.closeTab("T3"));
    } else if (x < 0.76 && !disjoint) {
      act(() => h.result.current.reopenTab("T3", false));
    } else if (x < 0.86) {
      win[w].poll();
    } else if (x < 0.93) {
      fault = r() < 0.5 ? "drop" : "busy";
    } else {
      act(() => h.result.current.setActiveTabId(["T1", "T2"][Math.floor(r() * 2)]));
    }
    await settle(Math.floor(r() * 140));
  }
  // drain
  fault = null;
  for (let round = 0; round < 3; round++) {
    for (const w of ["A", "B"] as const) {
      const h = win[w].h;
      if (h.result.current.saveError) await act(async () => { await h.result.current.retrySave(); });
      await act(async () => { await h.result.current.saveNow(); });
      win[w].poll();
      await settle(60);
    }
  }
  return { s, win, notices, last };
}

const content = (t: Record<string, unknown> | undefined) =>
  t ? canon({ title: t.title, raw_paths: t.raw_paths ?? null, positions: t.positions, closed: Boolean(t.closed_at) }) : "none";

function check(res: Awaited<ReturnType<typeof run>>, disjoint: boolean) {
  const { s, win, notices, last } = res;
  expect(s.puts()).toHaveLength(0); // the per-tab channel only
  // 1. convergence
  for (const w of ["A", "B"] as const) {
    const d = win[w].h.result.current.doc!;
    for (const id of ["T1", "T2", "T3"]) {
      expect(content(d.tabs.find((t) => t.tab_id === id) as never), `${w} ${id}`).toBe(content(s.tab(id)));
    }
  }
  // values the server applied at some point
  const appliedVals = new Set<string>();
  for (const p of s.patches()) {
    for (const i of p.answer?.applied ?? []) {
      const o = p.body.ops[i];
      for (const [f, v] of Object.entries(o.fields ?? {})) appliedVals.add(`${o.tab_id} ${f} ${canon(v)}`);
    }
  }
  // 2. nothing lost silently
  for (const w of ["A", "B"] as const) {
    for (const [key, v] of last[w]) {
      const [tab, field] = key.split(" ");
      const onServer = canon((s.tab(tab) as Record<string, unknown> | undefined)?.[field]) === canon(v);
      const wasApplied = appliedVals.has(`${tab} ${field} ${canon(v)}`);
      const told = notices[w].some((n) => n.tabId === tab);
      expect(onServer || wasApplied || told, `${w} ${key}=${canon(v)}`).toBe(true);
      if (disjoint) expect(onServer, `disjoint ${w} ${key}`).toBe(true);
    }
  }
  // 3. an op_id is one op
  const byId = new Map<string, string>();
  for (const p of s.patches()) {
    for (const o of p.body.ops) {
      const c = canon(o);
      expect(byId.get(o.op_id) ?? c, o.op_id).toBe(c);
      byId.set(o.op_id, c);
    }
  }
  // 4. disjoint: nothing to report
  if (disjoint) expect([...notices.A, ...notices.B]).toEqual([]);
}

describe("two writers, random sequences", () => {
  it.each(Array.from({ length: 12 }, (_, i) => 101 + i))("overlapping, seed %i", async (seed) => {
    check(await run(seed, false), false);
  }, 30000);
  it.each(Array.from({ length: 8 }, (_, i) => 201 + i))("disjoint groups, seed %i", async (seed) => {
    check(await run(seed, true), true);
  }, 30000);
});
