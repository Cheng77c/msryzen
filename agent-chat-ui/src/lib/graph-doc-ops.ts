/**
 * Per-tab operations on the graph document (P5-W2; design §2.2–2.5).
 *
 * The workbench no longer writes the whole document. What this window has done since it last
 * matched the server is a queue of operations — field edits per field group, new tabs, closes,
 * reopens, sample exclusions — and the document on screen is always the server's last document
 * with that queue played onto it (`replayOps`). A flush sends the queue as `PATCH /graph-docs` ops,
 * each with an `op_id` fixed when the batch is built and never changed on a resend, so a request
 * whose answer was lost can be sent again byte for byte and the server answers it from its ledger.
 *
 * Pure functions only; the hook (use-graph-doc-sync) owns the timers and the refs.
 */
import type { GraphDocV3, GraphPanel, GraphTab } from "@/lib/graph-doc";

export type FieldGroup = "graph" | "inputs" | "meta";

/** The server's field groups (graph_doc.FIELD_GROUPS): two writers conflict only within one group. */
export const FIELD_GROUPS: Record<FieldGroup, readonly string[]> = {
  graph: ["steps", "edges", "positions"],
  inputs: ["raw_paths", "fasta_path", "annotation_path", "samples"],
  meta: ["title", "title_by", "template_id", "data_requirements", "dataset_context"],
};
export const GROUPS: readonly FieldGroup[] = ["graph", "inputs", "meta"];
export const GROUP_OF: Readonly<Record<string, FieldGroup>> = Object.fromEntries(
  GROUPS.flatMap((g) => FIELD_GROUPS[g].map((f) => [f, g] as const)),
);

/** A stored revision as the server reads it (graph_doc.as_int): a damaged one is 0. */
export function asInt(value: unknown): number {
  if (typeof value === "boolean") return 0;
  if (typeof value === "number") return Number.isFinite(value) ? Math.max(Math.trunc(value), 0) : 0;
  if (typeof value === "string" && /^\s*[+-]?\d+\s*$/.test(value)) return Math.max(parseInt(value, 10), 0);
  return 0;
}

export type RunRef = { manifest_id: string; version: number };

/** Two JSON values are the same once object keys are sorted (the server's json.dumps(sort_keys=True)). */
export function sameJson(a: unknown, b: unknown): boolean {
  const canon = (v: unknown): string =>
    JSON.stringify(v, (_k, x) =>
      x && typeof x === "object" && !Array.isArray(x)
        ? Object.fromEntries(Object.keys(x).sort().map((k) => [k, (x as Record<string, unknown>)[k]]))
        : x,
    ) ?? "undefined";
  return canon(a) === canon(b);
}

/** One queued operation. `n` orders the queue; a set entry holds the latest local value of each field. */
export type QueuedOp =
  | { kind: "set"; n: number; panel: GraphPanel; tab_id: string; group: FieldGroup; fields: Record<string, unknown> }
  | { kind: "create"; n: number; panel: GraphPanel; tab_id: string; tab: GraphTab }
  | { kind: "close" | "reopen"; n: number; panel: GraphPanel; tab_id: string; at: string }
  | { kind: "exclude"; n: number; panel: GraphPanel; tab_id: string; samples: string[]; run: RunRef };

export const tabKey = (panel: string, tabId: string) => `${panel} ${tabId}`;
export const opKey = (o: { panel: string; tab_id: string }) => tabKey(o.panel, o.tab_id);

/**
 * Record a local edit of `fields` on a tab. Fields that are not in a group (`runs`, `selection`,
 * timestamps) are not the server's to take from a client and are ignored here. An unsent new tab
 * takes the edit into its own content; otherwise the unsent entry of the same (tab, group) takes it,
 * unless the tab was closed or reopened after that entry (the order is kept then).
 */
export function enqueueFields(
  queue: QueuedOp[],
  panel: GraphPanel,
  tabId: string,
  fields: Record<string, unknown>,
  nextN: () => number,
): QueuedOp[] {
  const key = tabKey(panel, tabId);
  const byGroup = new Map<FieldGroup, Record<string, unknown>>();
  for (const [f, v] of Object.entries(fields)) {
    const g = GROUP_OF[f];
    if (!g) continue;
    byGroup.set(g, { ...(byGroup.get(g) ?? {}), [f]: v });
  }
  if (byGroup.size === 0) return queue;
  const out = [...queue];
  const create = out.findIndex((o) => o.kind === "create" && opKey(o) === key);
  if (create >= 0) {
    const c = out[create] as Extract<QueuedOp, { kind: "create" }>;
    const merged = { ...c.tab };
    for (const part of byGroup.values()) Object.assign(merged, part);
    out[create] = { ...c, tab: merged };
    return out;
  }
  for (const [g, part] of byGroup) {
    let at = -1;
    for (let i = out.length - 1; i >= 0; i--) {
      const o = out[i];
      if (opKey(o) !== key) continue;
      if (o.kind === "close" || o.kind === "reopen") break;
      if (o.kind === "set" && o.group === g) { at = i; break; }
    }
    if (at >= 0) {
      const s = out[at] as Extract<QueuedOp, { kind: "set" }>;
      out[at] = { ...s, fields: { ...s.fields, ...part } };
    } else {
      out.push({ kind: "set", n: nextN(), panel, tab_id: tabId, group: g, fields: part });
    }
  }
  return out;
}

type Rec = Record<string, unknown>;
const isRec = (x: unknown): x is Rec => typeof x === "object" && x !== null && !Array.isArray(x);
const keyed = (raw: unknown): GraphTab | null =>
  isRec(raw) && typeof raw.tab_id === "string" && raw.tab_id !== "" &&
  (raw.panel === "top-down" || raw.panel === "bottom-up")
    ? (raw as unknown as GraphTab)
    : null;

function withExclusion(tab: GraphTab, op: Extract<QueuedOp, { kind: "exclude" }>): GraphTab | null {
  const sm = (tab as { samples?: { manifest_id?: string; version?: number; excluded?: string[] } }).samples;
  if (!isRec(sm) || sm.manifest_id !== op.run.manifest_id || sm.version !== op.run.version) return null;
  const excluded = Array.isArray(sm.excluded) ? [...sm.excluded] : [];
  const have = new Set(excluded.map((k) => String(k).toLowerCase()));
  for (const k of op.samples) {
    if (!have.has(k.toLowerCase())) {
      excluded.push(k);
      have.add(k.toLowerCase());
    }
  }
  return { ...tab, samples: { ...sm, excluded } } as GraphTab;
}

/**
 * The document this window shows: the server's document with the queue played onto it, in order.
 * A tab the queue does not name is the server's own object (memoisation on it holds). The
 * server's activity pointers are kept: which tab this window shows is not part of the document.
 * `dropped` receives the exclusions whose tab no longer refers to their run.
 */
export function replayOps(
  server: GraphDocV3 | null,
  ops: readonly QueuedOp[],
  dropped?: Array<Extract<QueuedOp, { kind: "exclude" }>>,
): GraphDocV3 {
  const base: GraphDocV3 = server ?? {
    schema_version: 3, active_tab_id: null, panel_active: { "top-down": null, "bottom-up": null }, tabs: [],
  };
  if (ops.length === 0) return base;
  const raw = Array.isArray(base.tabs) ? [...base.tabs] : [];
  const index = new Map<string, number>();
  raw.forEach((t, i) => {
    const k = keyed(t);
    if (k) index.set(tabKey(k.panel, k.tab_id), i);
  });
  for (const op of ops) {
    const k = opKey(op);
    const i = index.get(k);
    if (op.kind === "create") {
      if (i === undefined) {
        index.set(k, raw.length);
        raw.push({ ...op.tab, panel: op.panel, tab_id: op.tab_id });
      }
      continue;
    }
    if (i === undefined) {
      if (op.kind === "exclude") dropped?.push(op);
      continue;
    }
    const tab = raw[i] as GraphTab;
    if (op.kind === "set") raw[i] = { ...tab, ...op.fields } as GraphTab;
    else if (op.kind === "close") raw[i] = { ...tab, closed_at: op.at || tab.closed_at || "closed" };
    else if (op.kind === "reopen") {
      if (tab.closed_at) {
        const { closed_at: _c, ...rest } = tab;
        raw[i] = rest as GraphTab;
      }
    } else if (op.kind === "exclude") {
      const next = withExclusion(tab, op);
      if (next) raw[i] = next;
      else dropped?.push(op);
    }
  }
  return { ...base, tabs: raw };
}

/** What the server is told for one queued op (design 2.2; schemas/contracts/graph-docs-patch-request.json). */
export type WireOp = Record<string, unknown> & { op: string; op_id: string; panel: GraphPanel };

export type Synced = { epoch?: string; groups: Partial<Record<FieldGroup, number>> };

export function toWire(
  o: QueuedOp,
  opId: string,
  synced: Synced | undefined,
  editedKeys?: Record<string, string[]>,
): WireOp {
  switch (o.kind) {
    case "set": {
      const w: WireOp = {
        op: "set_fields", op_id: opId, panel: o.panel, tab_id: o.tab_id,
        base_rev: synced?.groups[o.group] ?? 0, fields: o.fields,
      };
      if (synced?.epoch) w.base_epoch = synced.epoch;
      if (o.group === "graph" && "steps" in o.fields && editedKeys && Object.keys(editedKeys).length > 0) {
        w.edited_keys = { [o.tab_id]: editedKeys };
      }
      return w;
    }
    case "create": {
      // the server keeps its own bookkeeping; a closed mark is not created, it is a close
      const { rev: _r, group_rev: _g, epoch: _e, closed_at: _c, updated_at: _u, ...tab } =
        o.tab as GraphTab & { rev?: unknown; group_rev?: unknown; epoch?: unknown };
      return { op: "create_tab", op_id: opId, panel: o.panel, tab: { ...tab, panel: o.panel, tab_id: o.tab_id } };
    }
    case "close":
    case "reopen":
      return { op: o.kind, op_id: opId, panel: o.panel, tab_id: o.tab_id };
    case "exclude":
      return { op: "exclude", op_id: opId, panel: o.panel, tab_id: o.tab_id, samples: o.samples, run: o.run };
  }
}

/**
 * How much of the queue goes into one request. A close (or reopen) of a tab that already has
 * content ops in the batch waits for the next request: the server runs close/reopen before content
 * ops, so in one request the user's own last edit would meet their own close as `tab_closed`.
 */
export function batchLength(queue: readonly QueuedOp[]): number {
  const content = new Set<string>();
  for (let i = 0; i < queue.length; i++) {
    const o = queue[i];
    if ((o.kind === "close" || o.kind === "reopen") && content.has(opKey(o))) return i;
    if (o.kind === "set" || o.kind === "exclude") content.add(opKey(o));
  }
  return queue.length;
}

/**
 * Design 2.5: what a conflict comes to, per (op kind, reason). Anything not in this table is a
 * combination the design does not know; the hook treats it as a program error (logged, the op
 * dropped and reported, the document read again) instead of guessing.
 */
export type FoldAction =
  | "drop_group" // the server's group wins; this group's unsaved edits are dropped and reported
  | "drop_tab_closed" // the tab stays closed; this tab's unsaved content edits are dropped and reported
  | "drop_tab_exists" // the server's tab of that id wins; this window's new tab is dropped and reported
  | "drop_exclusion" // handed back to the caller as `changed` (DEC-098/103)
  | "noop"; // nothing to undo (reopen of an open tab)

export const FOLD_TABLE: Readonly<Record<string, Readonly<Record<string, FoldAction>>>> = {
  set_fields: {
    group_changed: "drop_group",
    tab_recreated: "drop_group",
    after_conflict: "drop_group",
    tab_closed: "drop_tab_closed",
  },
  create_tab: { exists: "drop_tab_exists", after_conflict: "drop_tab_exists" },
  reopen: { not_closed: "noop" },
  exclude: { run_changed: "drop_exclusion", after_conflict: "drop_exclusion", tab_closed: "drop_exclusion" },
};

export function foldAction(op: string, reason: string): FoldAction | null {
  return FOLD_TABLE[op]?.[reason] ?? null;
}

/** Ops of a rejected (400/404) request that the answer names: `ops[i]`, or every op on a missing tab. */
export function rejectedIndices(wire: readonly WireOp[], detail: string, code: string | undefined): number[] {
  const m = /ops\[(\d+)\]/.exec(detail);
  if (m && Number(m[1]) < wire.length) return [Number(m[1])];
  if (code === "TAB_MISSING") {
    const t = /no tab '([^']*)' in panel '([^']*)'/.exec(detail);
    if (t) {
      const hit = wire.flatMap((w, i) => (w.tab_id === t[1] && w.panel === t[2] ? [i] : []));
      if (hit.length > 0) return hit;
    }
  }
  // An answer that names no op: only the ops the refusal can be about (review A-R2), else all.
  const has = (w: WireOp, keys: string[]) => {
    const f = (w.op === "create_tab" ? w.tab : w.fields) as Record<string, unknown> | undefined;
    return Boolean(f) && keys.some((k) => f![k] !== undefined && (k !== "samples" || f![k] !== null));
  };
  const about = code === "SAMPLES_REF_INVALID" ? (w: WireOp) => has(w, ["samples"])
    : code === "INVALID_GRAPH_DOC" ? (w: WireOp) => w.op === "create_tab" || has(w, ["steps", "edges"])
      : null;
  if (about) {
    const hit = wire.flatMap((w, i) => (about(w) ? [i] : []));
    if (hit.length > 0) return hit;
  }
  return wire.map((_, i) => i);
}
