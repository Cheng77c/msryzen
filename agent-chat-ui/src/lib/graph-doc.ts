/**
 * Graph document v3 REST client (tool-layer design §9.1).
 *
 *   GET /graph-docs?thread_id=  → {doc: GraphDocV3 | null, version: number}
 *   PUT /graph-docs             → {ok, updated_at, version}
 *                              → 409 {ok: false, error, version, doc}
 *
 * One document per thread, replacing the per-(thread, panel) v2 snapshot the
 * bottom-up panel still writes. Every tab records the panel it came from and
 * `(panel, tab_id)` is the unique key; the backend mirrors each panel's view
 * back to the legacy table, so both hooks can run side by side during the
 * transition.
 *
 * Addressing mirrors lib/tabbed-draft-sync.ts: both the GET and the PUT go to
 * the backend `resolveBrowserApiBase()` names (on a loaded dev box the
 * single-worker Next dev server adds ~1.5–2s per request), and fall back to
 * the Next catch-all proxy when it names none — `src/app/api/[...path]/route.ts`
 * exports PUT and forwards the body for every non-GET/HEAD method, so no
 * dedicated route file is needed. Resolved per call, never at import time:
 * with the base captured in a module constant a runtime `?apiUrl=` reached the
 * reads and not the writes, i.e. read from one backend and wrote to another.
 *
 * Writes carry the version they are based on (migration 015). A PUT that lost
 * a race comes back 409 *with the server's current document*, which is what
 * lets `mergeAgentTabs` fold in the tabs the agent created while the user was
 * editing instead of deleting them.
 */

import { resolveBrowserApiBase } from "@/lib/backend-url";
import type { TabSamples } from "@/lib/sample-manifests";
import type { TabSlice } from "@/lib/tabbed-draft-sync";

export type GraphPanel = "top-down" | "bottom-up";

/** A v2 tab plus the panel that owns it. Contents are stored verbatim, so
 *  `raw_paths` / `dataset_context` / `template_id` survive a round-trip. */
export type GraphTab = TabSlice & {
  panel: GraphPanel;
  /** Who last named the tab; the agent never overwrites a `user` title. */
  title_by?: "user" | "agent";
  /** The other two datasets a run takes, chosen on the workbench's dataset
   *  bar (C2c). `raw_paths` holds the spectra; these name the sequence
   *  database and the annotation file, so neither has to be recognised by
   *  its extension among the spectra. */
  fasta_path?: string | null;
  annotation_path?: string | null;
  /** The sample manifest version this graph runs and the samples switched off
   *  (P3-D1). While it is set, the run's spectra are the manifest's switched-on rows. */
  samples?: TabSamples | null;
  /** ISO time the user closed the tab. Closing only sets this mark: the tab,
   *  its runs and its products stay in the document (D10). Reopening removes
   *  it. Anything truthy counts as closed, as on the backend. */
  closed_at?: string | null;
  /** The graph this one was cloned from (`clone_tab`); the comparison's default baseline. */
  variant_of?: { tab_id: string; at?: string } | null;
};

export type GraphDocV3 = {
  schema_version: 3;
  active_tab_id: string | null;
  /** Per-panel active tab. `panel_view` builds each legacy snapshot's
   *  `active_tab_id` from this, so it has to stay in step. */
  panel_active?: Partial<Record<GraphPanel, string | null>>;
  tabs: GraphTab[];
  /** The tab the agent last edited; where edit_workflow/run_workflow go when
   *  the call names no tab. Written by the agent, carried through here. */
  agent_tab_id?: string | null;
  updated_at?: string;
  panel_updated_at?: Partial<Record<GraphPanel, string>>;
  panel_schema?: Partial<Record<GraphPanel, number>>;
};

/** A document with the version to base the next write on. A thread with no
 *  document yet reads as version 0, which is a perfectly good base version. */
export type GraphDocRead = {
  doc: GraphDocV3 | null;
  version: number;
  /** The read itself failed (network error or a non-2xx answer). `doc: null`
   *  then means "unknown", not "the server has no document" — treating it as
   *  an empty document lets the next save overwrite the server's graph. */
  failed?: boolean;
};

export type GraphDocSaveResult = {
  ok: boolean;
  updated_at?: string;
  /** The version now stored — after a successful write, and after a 409. */
  version?: number;
  /** HTTP status; 409 means "somebody wrote first, here is their document". */
  status?: number;
  /** The server's current document, present on 409. */
  doc?: GraphDocV3 | null;
};

export async function fetchGraphDoc(threadId: string): Promise<GraphDocRead> {
  const base = resolveBrowserApiBase() || "/api";
  // A failed read (backend briefly down while hot-reloading, a 5xx) is
  // reported as `failed`, never as "no document": the poll just skips that
  // tick, and the initial restore refuses to start from an empty graph.
  try {
    const r = await fetch(
      `${base}/graph-docs?thread_id=${encodeURIComponent(threadId)}`,
      { cache: "no-store" },
    );
    if (!r.ok) return { doc: null, version: 0, failed: true };
    const body = (await r.json()) as { doc: GraphDocV3 | null; version?: number };
    return { doc: body.doc ?? null, version: body.version ?? 0 };
  } catch {
    return { doc: null, version: 0, failed: true };
  }
}

/** The parameter keys the user edited, `{tab_id: {step_id: [key]}}`. Sent with a
 *  whole-document write so the backend can label them `user` even when the
 *  value is the stored one (DEC-079 supplement). */
export type EditedKeys = Record<string, Record<string, string[]>>;

export async function saveGraphDoc(
  threadId: string,
  doc: GraphDocV3,
  baseVersion?: number,
  editedKeys?: EditedKeys,
): Promise<GraphDocSaveResult> {
  const base = resolveBrowserApiBase() || "/api";
  const r = await fetch(`${base}/graph-docs`, {
    method: "PUT",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      thread_id: threadId,
      doc,
      ...(baseVersion === undefined ? {} : { base_version: baseVersion }),
      ...(editedKeys && Object.keys(editedKeys).length > 0 ? { edited_keys: editedKeys } : {}),
    }),
  });
  if (r.status === 409) {
    const body = (await r.json()) as { version?: number; doc?: GraphDocV3 | null };
    return { ok: false, status: 409, version: body.version, doc: body.doc ?? null };
  }
  if (!r.ok) return { ok: false, status: r.status };
  return {
    ...((await r.json()) as { ok: boolean; updated_at?: string; version?: number }),
    status: r.status,
  };
}

/** How long one write request may take before it counts as a transport failure (E-P11). */
export const WRITE_LIMIT_MS = 15000;

/** The answer to PATCH /graph-docs (P5-W1), as the save path acts on it. */
export type GraphDocPatchAnswer = {
  ok: boolean;
  version: number;
  applied: number[];
  replayed?: number[];
  conflicts: Array<{ op: number; op_id?: string; reason: string; groups?: string[]; current_tab?: GraphTab | null }>;
  doc: GraphDocV3 | null;
};
export type GraphDocPatchResult = {
  status: number;
  /** ok: every op applied or replayed. conflict: 409, some op lost its premise (fold it).
   *  busy / failed: send the same request again (503 BUSY, other 5xx, network, time limit).
   *  rejected: 400/404, deterministic, never resent. op_id_conflict: a client bug (400 OP_ID_CONFLICT).
   *  unsupported: the backend has no PATCH (405): write with the versioned PUT instead. */
  kind: "ok" | "conflict" | "busy" | "failed" | "rejected" | "op_id_conflict" | "unsupported";
  answer?: GraphDocPatchAnswer;
  detail?: string;
  code?: string;
};

/**
 * PATCH /graph-docs with a request body that is already a string: a resend after a lost answer must
 * be the same bytes (same op_ids, same content), so the caller keeps the string and sends it again.
 */
export async function patchGraphDoc(body: string): Promise<GraphDocPatchResult> {
  const base = resolveBrowserApiBase() || "/api";
  const ctl = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const limit = new Promise<"timeout">((r) => {
    timer = setTimeout(() => {
      ctl.abort();
      r("timeout");
    }, WRITE_LIMIT_MS);
  });
  try {
    const r = await Promise.race([
      fetch(`${base}/graph-docs`, {
        method: "PATCH",
        headers: { "content-type": "application/json" },
        body,
        signal: ctl.signal,
      }),
      limit,
    ]);
    if (r === "timeout") return { status: 0, kind: "failed", detail: "timeout" };
    let json: Record<string, unknown> = {};
    try {
      json = ((await Promise.race([r.json(), limit])) ?? {}) as Record<string, unknown>;
      if ((json as unknown) === "timeout") return { status: 0, kind: "failed", detail: "timeout" };
    } catch {
      json = {};
    }
    const detail = typeof json.detail === "string" ? json.detail : undefined;
    const code = typeof json.code === "string" ? json.code : undefined;
    if (r.status === 200 || r.status === 409) {
      if (!Array.isArray(json.applied) || !Array.isArray(json.conflicts) || typeof json.version !== "number") {
        // a 200/409 that is not a PATCH answer: the request may or may not have been taken
        return { status: r.status, kind: "failed", detail: "unreadable answer" };
      }
      return {
        status: r.status,
        kind: r.status === 200 ? "ok" : "conflict",
        answer: json as unknown as GraphDocPatchAnswer,
      };
    }
    if (r.status === 405 || r.status === 501 || (r.status === 404 && !code)) return { status: r.status, kind: "unsupported" };
    if (r.status === 503) return { status: r.status, kind: "busy", detail, code };
    if (r.status === 400 && code === "OP_ID_CONFLICT") return { status: r.status, kind: "op_id_conflict", detail, code };
    if (r.status === 400 || r.status === 404) return { status: r.status, kind: "rejected", detail: detail ?? `HTTP ${r.status}`, code };
    return { status: r.status, kind: "failed", detail, code };
  } catch {
    return { status: 0, kind: "failed" };
  } finally {
    clearTimeout(timer);
  }
}

/** What the local document has done since it last matched the server: tabs
 *  closed or reopened (in order), and tabs whose content was edited or added.
 *  Keys are `tabKeyOf(panel, tab_id)`. */
export type PendingOps = {
  lifecycle: ReadonlyArray<{ kind: "close" | "reopen"; panel: GraphPanel; tab_id: string; at: string }>;
  touched: ReadonlySet<string>;
  /** Exclusions of samples (P5), each conditional on the manifest version the run was made from. */
  exclusions?: ReadonlyArray<PendingExclusion>;
  /** Tabs whose sample list (`samples`) the local side edited. Given, a touched tab that is not in it takes
   *  the server's `samples`: an edit of anything else never writes a stale manifest back. Not given: the
   *  local content wins whole (the rule before DEC-103). */
  samplesEdited?: ReadonlySet<string>;
};

/** A queued exclusion: replayed on the server's tab only while that tab still refers to `run`. */
export type PendingExclusion = {
  n: number;
  panel: GraphPanel;
  tab_id: string;
  samples: readonly string[];
  run: { manifest_id: string; version: number };
};

export const tabKeyOf = (panel: string, tabId: string) => `${panel} ${tabId}`;

/**
 * After a 409: the server's document is the base, and the local operations are
 * played onto it again.
 *
 *  - a tab the local side edited (or added) keeps its local content, but its
 *    open/closed state comes from the server;
 *  - then the local closes and reopens are replayed, in order;
 *  - every other tab, including ones the server has and the local side does not
 *    (the agent's new tabs), is the server's own — so a tab another window
 *    closed or reopened is not reverted by this window's unrelated write;
 *  - the active tab stays the user's if it is still open, else the server's.
 */
export function rebaseOnServer(
  local: GraphDocV3,
  server: GraphDocV3 | null,
  ops: PendingOps,
  /** Receives the exclusions that were not replayed (the server's tab no longer refers to their run). */
  dropped?: PendingExclusion[],
): GraphDocV3 {
  if (!server) return local;
  const keyed = (raw: unknown): GraphTab | null =>
    isRecord(raw) && typeof raw.tab_id === "string" && raw.tab_id !== "" &&
    (raw.panel === "top-down" || raw.panel === "bottom-up")
      ? (raw as unknown as GraphTab)
      : null;
  const localTabs = (Array.isArray(local.tabs) ? local.tabs : []).flatMap((r) => keyed(r) ?? []);
  const serverTabs = (Array.isArray(server.tabs) ? server.tabs : []).flatMap((r) => keyed(r) ?? []);
  const localByKey = new Map(localTabs.map((t) => [tabKeyOf(t.panel, t.tab_id), t]));
  const serverKeys = new Set(serverTabs.map((t) => tabKeyOf(t.panel, t.tab_id)));
  let tabs: GraphTab[] = serverTabs.map((st) => {
    const k = tabKeyOf(st.panel, st.tab_id);
    const lt = localByKey.get(k);
    if (!lt || !ops.touched.has(k)) return st;
    const { closed_at: _own, ...content } = lt;
    if (ops.samplesEdited && !ops.samplesEdited.has(k)) {
      const sv = (st as { samples?: unknown }).samples;
      if (sv === undefined) delete (content as { samples?: unknown }).samples;
      else (content as { samples?: unknown }).samples = sv;
    }
    return st.closed_at ? { ...content, closed_at: st.closed_at } : (content as GraphTab);
  });
  tabs.push(...localTabs.filter((t) => !serverKeys.has(tabKeyOf(t.panel, t.tab_id))));
  for (const op of ops.lifecycle) {
    tabs = tabs.map((t) => {
      if (t.panel !== op.panel || t.tab_id !== op.tab_id) return t;
      if (op.kind === "close") return { ...t, closed_at: op.at };
      const { closed_at: _closed, ...rest } = t;
      return rest as GraphTab;
    });
  }
  // An exclusion is written onto the server's own tab, and only while that tab still refers to the
  // manifest version the run was made from. A tab whose sample list was edited here keeps the local
  // content (the exclusion is already in it; DEC-054 item 3); any other tab has the server's list.
  for (const op of ops.exclusions ?? []) {
    const ok = tabKeyOf(op.panel, op.tab_id);
    if (ops.touched.has(ok) && (!ops.samplesEdited || ops.samplesEdited.has(ok))) continue;
    let replayed = false;
    tabs = tabs.map((t) => {
      if (t.panel !== op.panel || t.tab_id !== op.tab_id) return t;
      const sm = (t as { samples?: { manifest_id?: string; version?: number; excluded?: string[] } }).samples;
      if (!sm || typeof sm !== "object" || sm.manifest_id !== op.run.manifest_id || sm.version !== op.run.version) return t;
      replayed = true;
      const have = new Set((sm.excluded ?? []).map((k) => k.toLowerCase()));
      return {
        ...t,
        samples: { ...sm, excluded: [...(sm.excluded ?? []), ...op.samples.filter((k) => !have.has(k.toLowerCase()))] },
      } as GraphTab;
    });
    if (!replayed) dropped?.push(op);
  }
  const merged: GraphDocV3 = {
    ...server,
    tabs,
    active_tab_id: local.active_tab_id ?? server.active_tab_id ?? null,
    panel_active: { ...(server.panel_active ?? {}), ...(local.panel_active ?? {}) },
  };
  const open = new Set(openTabs(merged).map((t) => t.tab_id));
  const prefer = [local.active_tab_id, server.active_tab_id].find((id) => id && open.has(id)) ?? null;
  return repoint(merged, prefer);
}

// ── Closed tabs ─────────────────────────────────────────────────────────────
// Closing a tab marks it (`closed_at`) instead of deleting it, so the document
// holds open and closed tabs side by side and every reader has to pick.

export function isClosed(tab: { closed_at?: unknown }): boolean {
  return Boolean(tab.closed_at);
}

const isRecord = (x: unknown): x is Record<string, unknown> =>
  typeof x === "object" && x !== null && !Array.isArray(x);

/** A record of this id (and panel, when given); anything else in the list never matches. */
const isMatch = (t: unknown, tabId: string, panel?: GraphPanel): boolean =>
  isRecord(t) && t.tab_id === tabId && (panel === undefined || t.panel === panel);

/**
 * A tab record the panel can render, or null for one it cannot (no `tab_id`).
 * One damaged record — a missing list, a wrong type — is repaired in the copy
 * handed out rather than allowed to take the whole panel down. A sound tab is
 * returned as is, so memoisation on it holds.
 */
export function normalizeTab(raw: unknown): GraphTab | null {
  if (!isRecord(raw) || typeof raw.tab_id !== "string" || raw.tab_id === "") return null;
  const t = raw as unknown as GraphTab;
  const panelOk = t.panel === "top-down" || t.panel === "bottom-up";
  if (
    panelOk && typeof t.title === "string" && typeof t.origin === "string" &&
    Array.isArray(t.steps) && Array.isArray(t.edges) && isRecord(t.positions) &&
    Array.isArray(t.runs) && Array.isArray(t.selection)
  ) {
    return t;
  }
  return {
    ...t,
    panel: panelOk ? t.panel : "bottom-up",
    title: typeof t.title === "string" ? t.title : t.tab_id,
    origin: typeof t.origin === "string" ? t.origin : "user",
    steps: Array.isArray(t.steps) ? t.steps : [],
    edges: Array.isArray(t.edges) ? t.edges : [],
    positions: isRecord(t.positions) ? t.positions : {},
    runs: Array.isArray(t.runs) ? t.runs : [],
    selection: Array.isArray(t.selection) ? t.selection : [],
  };
}

function normalizedTabs(doc: GraphDocV3 | null | undefined): GraphTab[] {
  const tabs: unknown = doc?.tabs;
  if (!Array.isArray(tabs)) return [];
  return tabs.flatMap((raw) => {
    const t = normalizeTab(raw);
    return t ? [t] : [];
  });
}

/** The tabs that have not been closed, in document order. */
export function openTabs(doc: GraphDocV3 | null | undefined): GraphTab[] {
  return normalizedTabs(doc).filter((t) => !isClosed(t));
}

/** The closed tabs, most recently closed first. A `closed_at` that is not a
 *  readable time sorts last rather than breaking the list. */
export function closedTabs(doc: GraphDocV3 | null | undefined): GraphTab[] {
  const at = (t: GraphTab) => {
    const ms = Date.parse(String(t.closed_at));
    return Number.isNaN(ms) ? -Infinity : ms;
  };
  return normalizedTabs(doc)
    .filter(isClosed)
    .sort((a, b) => at(b) - at(a));
}

/**
 * The tab the canvas shows. `active_tab_id` when it names an open tab; when it
 * does not (closed, missing, or never set — an agent's first tab in an empty
 * thread), the agent's tab, then any panel's pointer, then the first open tab.
 * Never a closed tab.
 */
export function resolveActiveTabId(doc: GraphDocV3 | null | undefined): string | null {
  if (!doc) return null;
  const open = new Set(openTabs(doc).map((t) => t.tab_id));
  if (open.size === 0) return null;
  const candidates = [
    doc.active_tab_id,
    doc.agent_tab_id,
    ...Object.values(doc.panel_active ?? {}),
  ];
  for (const id of candidates) if (id && open.has(id)) return id;
  return open.values().next().value ?? null;
}

/** Point `active_tab_id` and each panel's pointer only at open tabs. */
function repoint(doc: GraphDocV3, preferred: string | null): GraphDocV3 {
  const open = openTabs(doc);
  const ids = new Set(open.map((t) => t.tab_id));
  const active = preferred && ids.has(preferred)
    ? preferred
    : doc.active_tab_id && ids.has(doc.active_tab_id)
      ? doc.active_tab_id
      : (open[0]?.tab_id ?? null);
  const panel_active: Record<string, string | null> = {};
  for (const panel of ["top-down", "bottom-up"] as const) {
    const cur = doc.panel_active?.[panel] ?? null;
    panel_active[panel] = cur && open.some((t) => t.tab_id === cur && t.panel === panel)
      ? cur
      : (open.find((t) => t.panel === panel)?.tab_id ?? null);
  }
  return { ...doc, active_tab_id: active, panel_active: panel_active as GraphDocV3["panel_active"] };
}

/**
 * `doc` with one tab closed: marked, never removed. When it was the active tab
 * the canvas falls back to the tab before it. May leave no open tab; the caller
 * decides what to show then.
 */
export function closeTabIn(
  doc: GraphDocV3,
  tabId: string,
  nowIso: string,
  panel?: GraphPanel,
): GraphDocV3 {
  const same = (t: unknown) => isMatch(t, tabId, panel);
  const before = openTabs(doc);
  const idx = before.findIndex(same);
  if (idx < 0) return doc;
  // Matched by (panel, tab_id): the two panels may each hold a tab of this id.
  const hit = before[idx];
  const marked: GraphDocV3 = {
    ...doc,
    tabs: doc.tabs.map((t) =>
      isRecord(t) && t.tab_id === hit.tab_id && t.panel === hit.panel ? { ...t, closed_at: nowIso } : t),
  };
  const remaining = before.filter((t) => t !== hit);
  const wasActive = resolveActiveTabId(doc) === tabId && !(remaining.some((t) => t.tab_id === tabId));
  const fallback = wasActive ? (remaining[Math.max(0, idx - 1)]?.tab_id ?? null) : null;
  return repoint(marked, fallback ?? resolveActiveTabId(marked));
}

/** `doc` with a closed tab open again, exactly as it was closed: the mark is
 *  removed and nothing else about the tab changes. */
export function reopenTabIn(doc: GraphDocV3, tabId: string, panel?: GraphPanel): GraphDocV3 {
  const hit = (Array.isArray(doc.tabs) ? doc.tabs : []).find(
    (t) => isMatch(t, tabId, panel) && isClosed(t as GraphTab),
  ) as GraphTab | undefined;
  if (!hit) return doc;
  return {
    ...doc,
    tabs: doc.tabs.map((t) => {
      if (!isRecord(t) || t.tab_id !== hit.tab_id || t.panel !== hit.panel) return t;
      const { closed_at: _closed, ...rest } = t;
      return rest as GraphTab;
    }),
  };
}
