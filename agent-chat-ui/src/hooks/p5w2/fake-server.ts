// P5-W2 test double: a graph-docs backend with the semantics of P5-W1 (store.patch_graph_doc,
// graph_doc.stamp_revs, api/dag.py), small enough to read in one sitting. GET, PATCH (per-tab
// conditional ops, op_id ledger with digests, after_conflict, close/reopen before content ops,
// 404 TAB_MISSING with rollback, 400 OP_ID_CONFLICT) and the old versioned PUT.
// Faults are injected per request: answer lost after the commit, 503 BUSY, 500, network error, hang.
import { vi } from "vitest";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";

type Rec = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any

const GROUPS: Record<string, string[]> = {
  graph: ["steps", "edges", "positions"],
  inputs: ["raw_paths", "fasta_path", "annotation_path", "samples"],
  meta: ["title", "title_by", "template_id", "data_requirements", "dataset_context"],
};
const GROUP_OF: Record<string, string> = Object.fromEntries(
  Object.entries(GROUPS).flatMap(([g, fs]) => fs.map((f) => [f, g])),
);
const ORDER: Record<string, number> = { create_tab: 0, close: 1, reopen: 1, set_fields: 2, exclude: 2 };
const REV_KEYS = new Set(["rev", "group_rev", "updated_at", "epoch"]);

export const canon = (v: unknown): string =>
  JSON.stringify(v, (_k, x) =>
    x && typeof x === "object" && !Array.isArray(x)
      ? Object.fromEntries(Object.keys(x).sort().map((k) => [k, (x as Rec)[k]]))
      : x,
  ) ?? "null";
const clone = <T,>(x: T): T => (x === undefined ? x : JSON.parse(JSON.stringify(x)));
const content = (t: Rec) => Object.fromEntries(Object.entries(t).filter(([k]) => !REV_KEYS.has(k)));
const asInt = (v: unknown) => {
  if (typeof v === "boolean") return 0;
  const n = typeof v === "number" ? v : typeof v === "string" && /^\s*[+-]?\d+\s*$/.test(v) ? parseInt(v, 10) : NaN;
  return Number.isFinite(n) ? Math.max(Math.trunc(n), 0) : 0;
};

export type Fault = "drop" | "busy" | "500" | "network" | "hang" | "unsupported" | null;

export type FakeServer = ReturnType<typeof fakeServer>;

/** The server whose fetch stub was installed last. */
export const installed: { server: FakeServer | null } = { server: null };

/**
 * `fakeServer(initial)` — one thread's document. `install()` stubs global fetch with it; several
 * hooks (two windows) can share one server. `fault(fn)` decides, per PATCH/PUT request, what goes
 * wrong with it.
 */
export function fakeServer(initial: GraphDocV3 | null, opts: { patch?: boolean } = {}) {
  let epochSeq = 0;
  let clock = 0;
  const now = () => `2026-10-09T00:00:${String(++clock).padStart(2, "0")}Z`;
  const s = {
    doc: null as Rec | null,
    version: 0,
    ledger: new Map<string, Rec>(),
    patchSupported: opts.patch !== false,
    fault: null as null | ((kind: "PATCH" | "PUT", body: Rec) => Fault),
    requests: [] as Array<{ method: string; body: Rec; raw: string; status?: number; answer?: Rec }>,
    gets: 0,
    gate: null as Promise<void> | null,
  };

  function stamp(prev: Rec | null, doc: Rec): Rec {
    const stored = new Map<string, Rec>();
    for (const t of prev?.tabs ?? []) if (t && t.tab_id) stored.set(`${t.panel} ${t.tab_id}`, t);
    for (const t of doc.tabs ?? []) {
      if (!t || !t.tab_id) continue;
      const old = stored.get(`${t.panel} ${t.tab_id}`);
      if (!old) {
        t.rev = 1;
        t.group_rev = { graph: 1, inputs: 1, meta: 1 };
        t.epoch = `e${++epochSeq}`;
        continue;
      }
      if (old.epoch !== undefined) t.epoch = old.epoch;
      if (canon(content(t)) === canon(content(old))) {
        if ("rev" in old) t.rev = old.rev; else delete t.rev;
        if (old.group_rev) t.group_rev = clone(old.group_rev); else delete t.group_rev;
        continue;
      }
      const rev = asInt(old.rev) + 1;
      if (old.epoch === undefined) t.epoch = `e${++epochSeq}`;
      const og = old.group_rev && typeof old.group_rev === "object" ? old.group_rev : {};
      const groups: Rec = { graph: asInt(og.graph), inputs: asInt(og.inputs), meta: asInt(og.meta) };
      for (const [g, fs] of Object.entries(GROUPS)) {
        if (fs.some((f) => canon(t[f]) !== canon(old[f]))) groups[g] = rev;
      }
      t.rev = rev;
      t.group_rev = groups;
    }
    return doc;
  }

  function commit(doc: Rec) {
    s.doc = stamp(s.doc, doc);
    s.version += 1;
  }

  if (initial) commit(clone(initial) as Rec);
  // a document the server read at start has whatever revisions it had
  s.version = initial ? 1 : 0;

  const pub = () => clone(s.doc);

  function patch(body: Rec): { status: number; answer: Rec } {
    const ops: Rec[] = body.ops;
    const seen = new Set<string>();
    for (const [i, o] of ops.entries()) {
      if (seen.has(o.op_id)) return { status: 400, answer: { detail: `ops[${i}].op_id ${o.op_id} is used twice in one request`, code: "OP_ID_CONFLICT" } };
      seen.add(o.op_id);
    }
    const doc: Rec = clone(s.doc) ?? { schema_version: 3, active_tab_id: null, panel_active: { "top-down": null, "bottom-up": null }, tabs: [] };
    const outcomes: Rec[] = [];
    const replayed: number[] = [];
    const conflicted = new Set<string>();
    const ledger = new Map(s.ledger);
    let changed = false;
    const order = ops.map((_, i) => i).sort((a, b) => ORDER[ops[a].op] - ORDER[ops[b].op] || a - b);
    for (const i of order) {
      const o = ops[i];
      const d = canon(o);
      const hit = ledger.get(o.op_id);
      if (hit) {
        if (hit.d !== d) return { status: 400, answer: { detail: `ops[${i}].op_id ${o.op_id} was already used for a different op`, code: "OP_ID_CONFLICT" } };
        outcomes[i] = hit;
        replayed.push(i);
        if (hit.o === "conflict" && o.op !== "close") conflicted.add(`${o.panel} ${o.tab_id ?? o.tab?.tab_id}`);
        continue;
      }
      const tabs: Rec[] = doc.tabs;
      const find = (id: string) => tabs.find((t) => t && t.panel === o.panel && t.tab_id === id);
      const conflict = (reason: string, key: string, extra: Rec = {}) => {
        conflicted.add(key);
        return { o: "conflict", reason, ...extra };
      };
      let out: Rec = { o: "applied" };
      if (o.op === "create_tab") {
        const key = `${o.panel} ${o.tab.tab_id}`;
        if (conflicted.has(key)) out = conflict("after_conflict", key);
        else if (find(o.tab.tab_id)) out = conflict("exists", key);
        else {
          const t = clone(o.tab);
          for (const k of ["rev", "group_rev", "closed_at"]) delete t[k];
          tabs.push({ ...t, panel: o.panel });
          changed = true;
        }
      } else {
        const key = `${o.panel} ${o.tab_id}`;
        const tab = find(o.tab_id);
        if (o.op === "close") {
          if (tab && !tab.closed_at) { tab.closed_at = now(); changed = true; }
        } else if (o.op === "reopen") {
          if (tab && tab.closed_at) { delete tab.closed_at; changed = true; }
        } else if (!tab) {
          return { status: 404, answer: { detail: `no tab '${o.tab_id}' in panel '${o.panel}'`, code: "TAB_MISSING" } };
        } else if (conflicted.has(key)) out = conflict("after_conflict", key);
        else if (tab.closed_at) out = conflict("tab_closed", key);
        else if (o.op === "set_fields") {
          const groups = [...new Set(Object.keys(o.fields).map((f) => GROUP_OF[f]))].sort();
          const gr = tab.group_rev && typeof tab.group_rev === "object" ? tab.group_rev : {};
          const hitG = groups.filter((g) => asInt(gr[g]) > o.base_rev);
          if ("rev" in tab && o.base_rev > asInt(tab.rev)) out = conflict("group_changed", key, { groups });
          else if (o.base_epoch != null && tab.epoch != null && tab.epoch !== o.base_epoch) out = conflict("tab_recreated", key, { groups });
          else if (hitG.length) out = conflict("group_changed", key, { groups: hitG });
          else {
            const before = canon(Object.keys(o.fields).map((k) => tab[k]));
            Object.assign(tab, clone(o.fields));
            if (canon(Object.keys(o.fields).map((k) => tab[k])) !== before) changed = true;
          }
        } else {
          const ref = tab.samples;
          if (!ref || ref.manifest_id !== o.run.manifest_id || ref.version !== o.run.version) out = conflict("run_changed", key);
          else {
            const ex: string[] = [...(ref.excluded ?? [])];
            const known = new Set(ex.map((x) => x.toLowerCase()));
            for (const k of o.samples) if (!known.has(k.toLowerCase())) { ex.push(k); known.add(k.toLowerCase()); }
            if (ex.length !== (ref.excluded ?? []).length) { tab.samples = { ...ref, excluded: ex }; changed = true; }
          }
        }
      }
      outcomes[i] = { ...out, d };
      ledger.set(o.op_id, outcomes[i]);
    }
    s.ledger = ledger;
    if (changed) {
      doc.updated_at = now();
      commit(doc);
    }
    const byKey = new Map((s.doc?.tabs ?? []).map((t: Rec) => [`${t.panel} ${t.tab_id}`, t]));
    const applied: number[] = [];
    const conflicts: Rec[] = [];
    outcomes.forEach((out, i) => {
      const o = ops[i];
      if (out.o === "applied") applied.push(i);
      else conflicts.push({
        op: i, op_id: o.op_id, reason: out.reason, ...(out.groups ? { groups: out.groups } : {}),
        current_tab: clone(byKey.get(`${o.panel} ${o.tab_id ?? o.tab?.tab_id}`) ?? null),
      });
    });
    return {
      status: conflicts.length ? 409 : 200,
      answer: { ok: !conflicts.length, version: s.version, applied, conflicts, replayed: replayed.sort(), doc: pub() },
    };
  }

  function put(body: Rec): { status: number; answer: Rec } {
    if (body.base_version !== undefined && body.base_version !== s.version) {
      return { status: 409, answer: { ok: false, error: "conflict", version: s.version, doc: pub() } };
    }
    const doc = clone(body.doc);
    doc.updated_at = now();
    commit(doc);
    return { status: 200, answer: { ok: true, updated_at: doc.updated_at, version: s.version } };
  }

  const json = (status: number, answer: unknown) =>
    ({ ok: status >= 200 && status < 300, status, json: async () => clone(answer) }) as Response;

  const handler = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = String(input);
    if (!url.includes("/graph-docs")) return json(404, {});
    const method = init?.method ?? "GET";
    if (method === "GET") {
      s.gets += 1;
      return json(200, { doc: pub(), version: s.version });
    }
    const raw = String(init?.body);
    const body = JSON.parse(raw);
    const rec: (typeof s.requests)[number] = { method, body, raw };
    s.requests.push(rec);
    if (method === "PATCH" && !s.patchSupported) {
      rec.status = 405;
      return json(405, { detail: "Method Not Allowed" });
    }
    if (s.gate) await s.gate;
    const f = s.fault?.(method as "PATCH" | "PUT", body) ?? null;
    if (f === "network") throw new TypeError("Failed to fetch");
    if (f === "hang") return new Promise<Response>(() => {});
    if (f === "500") { rec.status = 500; return json(500, {}); }
    if (f === "busy") { rec.status = 503; return json(503, { detail: "the document keeps changing; retry", code: "BUSY" }); }
    const { status, answer } = method === "PATCH" ? patch(body) : put(body);
    rec.status = status;
    rec.answer = answer;
    if (f === "drop") throw new TypeError("Failed to fetch"); // committed, answer lost
    return json(status, answer);
  };

  const self = {
    state: s,
    install() {
      installed.server = self;
      const fn = vi.fn(handler);
      vi.stubGlobal("fetch", fn);
      return fn;
    },
    handler,
    /** Hold every write request until the returned function is called (the request is "in flight"). */
    gate() {
      let release!: () => void;
      s.gate = new Promise<void>((r) => { release = r; });
      return () => { s.gate = null; release(); };
    },
    /** Another writer (the agent, a script) changes the document directly, as a PUT would. */
    write(mut: (doc: Rec) => void) {
      const doc = clone(s.doc) ?? { schema_version: 3, active_tab_id: null, panel_active: {}, tabs: [] };
      mut(doc);
      doc.updated_at = now();
      commit(doc);
    },
    tab(id: string, panel = "bottom-up"): (GraphTab & Rec) | undefined {
      return clone((s.doc?.tabs ?? []).find((t: Rec) => t.tab_id === id && t.panel === panel));
    },
    patches() {
      return s.requests.filter((r) => r.method === "PATCH");
    },
    puts() {
      return s.requests.filter((r) => r.method === "PUT");
    },
  };
  return self;
}

export function mkTab(id: string, over: Partial<GraphTab> & Rec = {}): GraphTab {
  return {
    tab_id: id, panel: "bottom-up", title: id, origin: "user",
    steps: [], edges: [], positions: {}, runs: [], selection: [], ...over,
  } as GraphTab;
}

export function mkDoc(tabs: GraphTab[], over: Partial<GraphDocV3> = {}): GraphDocV3 {
  return {
    schema_version: 3,
    active_tab_id: tabs[0]?.tab_id ?? null,
    panel_active: { "top-down": null, "bottom-up": tabs[0]?.tab_id ?? null },
    tabs,
    ...over,
  };
}
