/**
 * useGraphDocSync — the workbench's canvas ↔ chat sync, over the whole v3
 * graph document (design §9.1).
 *
 * P5-W2 (DEC-008 save channel; phase-5 design §2.3–2.5): the one save channel now writes per-tab
 * operations, `PATCH /graph-docs`, instead of the whole document.
 *
 *  - What this window has done since it last matched the server is a queue of ops (field edits per
 *    field group, new tabs, closes, reopens, sample exclusions; lib/graph-doc-ops). The document on
 *    screen is always the server's last document with the queue played onto it.
 *  - A flush (one at a time) sends the queue with an `op_id` per op, the tab revision each edit is
 *    based on (`base_rev`, per field group) and the tab's `base_epoch`. The request body is built
 *    once and kept: after a lost answer, a 503 BUSY or a 5xx it is sent again byte for byte, so the
 *    server answers a replay from its ledger instead of judging it again.
 *  - 200: the answer's document is absorbed (new revisions included). 409: folded at once by the
 *    table in lib/graph-doc-ops (FOLD_TABLE): the server's group wins, the local edits of that group
 *    are dropped and the user is told; it is never retried. 400/404: deterministic, the op is not
 *    sent again; the server's words are shown. 400 OP_ID_CONFLICT is a program error: logged, the
 *    document read again, the ops re-sent with new ids.
 *  - The active tab and the selected steps are this window's own (lib/workbench-view): switching
 *    tabs or selecting a step writes nothing.
 *  - A backend without PATCH (405) is written with the old versioned whole-document PUT (merge on
 *    409, at most three rounds), as before.
 *
 * Every asynchronous result carries the thread epoch it was asked under and is dropped when that
 * changed; every request has a 15-second limit.
 */
"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { reportStartupItem } from "@/lib/startup-marks";
import {
  closedTabs as closedTabsOf,
  fetchGraphDoc,
  openTabs,
  patchGraphDoc,
  resolveActiveTabId,
  saveGraphDoc,
  WRITE_LIMIT_MS,
  type EditedKeys,
  type GraphDocPatchAnswer,
  type GraphDocPatchResult,
  type GraphDocV3,
  type GraphPanel,
  type GraphTab,
} from "@/lib/graph-doc";
import {
  asInt,
  batchLength,
  enqueueFields,
  foldAction,
  GROUP_OF,
  GROUPS,
  opKey,
  rejectedIndices,
  replayOps,
  sameJson,
  tabKey,
  toWire,
  type FieldGroup,
  type QueuedOp,
  type Synced,
  type WireOp,
} from "@/lib/graph-doc-ops";
import { loadView, publishHint, saveView, type WindowView } from "@/lib/workbench-view";

const DEBOUNCE_MS = 100;
/** How long `saveNow` waits for the backend to take a write before it says it failed. */
const SAVE_NOW_LIMIT_MS = 15000;
const POLL_MS = 2000;
/** 连续读取失败达到这个次数，就提示「当前显示的可能不是最新内容」，避免一次丢包就闪提示。 */
const READ_STALE_AFTER_FAILURES = 2;
/** PUT fallback only: conflict rounds before the server's document is taken. */
const MAX_FLUSH_ATTEMPTS = 3;
/** 写入因网络错误、503 或 5xx 失败时的退避重试间隔（毫秒）。重试发的是同一个请求（同一批 op_id、同样内容）。
 *  用完仍失败就置 saveError，改动留在待写队列里，等下一次编辑或「重新保存」。409 不走这里。 */
export const FLUSH_RETRY_DELAYS_MS = [400, 1200, 3000];

/**
 * The channel a hook starts on. "patch" in the product; a backend without PATCH moves a hook to
 * "put" by itself (405). Tests of the whole-document PUT channel (DEC-103's merge rules, which stay
 * as the fallback) start on "put" through this seam instead of answering 405 first.
 */
let defaultChannel: "patch" | "put" = "patch";
export function setDefaultGraphDocChannel(ch: "patch" | "put"): void {
  defaultChannel = ch;
}

/** New tabs are bottom-up for now: execution still goes through the BU submit
 *  path. Top-down's own tabs move into the document in C2b. */
const DEFAULT_PANEL: GraphPanel = "bottom-up";

type TabPatch = Partial<Omit<GraphTab, "tab_id">>;

/** A tab the agent created while the user was looking at another one. The
 *  user's view is not switched; the panel says so and offers the switch. */
export type AgentTabNotice = { tabId: string; title: string };

/** Why some of this window's edits are not on the server (design 2.5), or why its graph changed. */
export type GraphDocNotice = {
  kind: "changed" | "closed" | "missing" | "exists" | "closedElsewhere";
  tabId: string;
  title: string;
};

export type UseGraphDocSyncReturn = {
  /** The whole document, closed tabs included, with this window's selection on each tab. */
  doc: GraphDocV3 | null;
  /** Tabs that are not closed. Every reader of tabs that is not "the list of
   *  closed graphs" wants these. */
  tabs: GraphTab[];
  /** Closed tabs, most recently closed first. */
  closedTabs: GraphTab[];
  /** This window's graph. Never a closed tab. */
  activeTabId: string | null;
  setActiveTabId: (id: string) => void;
  /** Open a closed tab again, unchanged. Activates it unless `activate` is false. */
  reopenTab: (tabId: string, activate?: boolean, panel?: GraphPanel) => void;
  agentNotice: AgentTabNotice | null;
  dismissAgentNotice: () => void;
  /** The last fold or adoption that changed this window's graph under it. */
  notice: GraphDocNotice | null;
  dismissNotice: () => void;
  /** Reads of the document keep failing: what is shown may be out of date. */
  readStale: boolean;

  /** Edit a tab. Content fields are queued and written; `selection` is this window's own. */
  patchTab: (tabId: string, patch: TabPatch) => void;
  /** Say which parameter keys of a step the user just edited; the next write of
   *  that step's tab carries them as `edited_keys` (DEC-079 supplement). */
  markEdited: (tabId: string, stepId: string, keys: readonly string[]) => void;
  /** Queue samples into a tab's exclusion list, conditional on the manifest version (DEC-098). */
  excludeSamples: (tabId: string, samples: readonly string[], run: { manifest_id: string; version: number }) => Promise<ExcludeQueued>;
  /** Create a new tab. Returns its tab_id synchronously. */
  addTab: (init?: Partial<GraphTab>) => string;
  /** Close a tab: it gets a `closed_at` mark and stays in the document. When
   *  that leaves no open tab, a fresh empty one is added (never 0 open). */
  closeTab: (tabId: string, panel?: GraphPanel) => void;
  /** Rename. */
  renameTab: (tabId: string, title: string) => void;
  /** Force-pull the backend's current document (manual refresh button). */
  refetch: () => Promise<void>;
  /** Read the stored graph again and compare the tab's sample selection with the screen (see the hook). */
  verifyStored: (tabId: string) => Promise<{ ok: boolean; version: number; adopted: boolean }>;

  loading: boolean;
  /** The first read failed. `doc` stays null and nothing is written until
   *  `retryLoad` succeeds — an unreadable document is not an empty one. */
  loadError: boolean;
  retryLoad: () => Promise<void>;
  /** A write failed after every retry, or was refused; the edit is still shown. */
  saveError: boolean;
  /** The server's own words when it refused a write (400/404). */
  saveErrorDetail: string | null;
  retrySave: () => Promise<void>;
  /** Write whatever is waiting now and answer once it is stored: `ok` with the document version
   *  the backend now holds, or not ok when the write failed, was refused, lost a conflict or took
   *  too long. Nothing is waiting → ok at once. A run that depends on a stored edit waits on this. */
  saveNow: () => Promise<{ ok: boolean; version: number; dropped?: boolean }>;
};

/** What queueing an exclusion came to: `changed` when the local tab no longer refers to the run's manifest
 *  (nothing was queued); `dropped` settles if the queued exclusion is later dropped for the same reason. */
export type ExcludeQueued = { outcome: "queued" | "changed"; dropped: Promise<ExcludeDropReason> };
/** `changed`: the server's tab no longer refers to the run's manifest. `givenUp`: the save was given up
 *  (refused, or lost every conflict round of the PUT fallback); a failure to retry, not a change. */
export type ExcludeDropReason = "changed" | "givenUp";

function makeTabId(): string {
  return `tab_${Math.random().toString(36).slice(2, 10)}`;
}

function newOpId(): string {
  const c = (globalThis as { crypto?: { randomUUID?: () => string } }).crypto;
  return c?.randomUUID ? c.randomUUID() : `op_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`;
}

function makeEmptyTab(title: string, origin: GraphTab["origin"] = "user"): GraphTab {
  return {
    tab_id: makeTabId(),
    panel: DEFAULT_PANEL,
    title,
    origin,
    steps: [],
    edges: [],
    positions: {},
    runs: [],
    selection: [],
    raw_paths: [],
  };
}

type Batch =
  | { mode: "patch"; entries: QueuedOp[]; wire: WireOp[]; body: string; edited: EditedKeys }
  | { mode: "put"; entries: QueuedOp[]; edited: EditedKeys };

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
const sameList = (a: readonly string[] | undefined, b: readonly string[]) =>
  Array.isArray(a) && a.length === b.length && a.every((x, i) => x === b[i]);

export function useGraphDocSync(
  threadId: string | null | undefined,
  // Bump this (e.g. from stream message count) to force an immediate refetch
  // instead of waiting up to POLL_MS — so the agent's edit shows on the canvas
  // the moment its tool result streams in, rather than ~2s later.
  nudge: number = 0,
): UseGraphDocSyncReturn {
  const [doc, setDoc] = useState<GraphDocV3 | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState(false);
  const [saveError, setSaveError] = useState(false);
  const [saveErrorDetail, setSaveErrorDetail] = useState<string | null>(null);
  const [readStale, setReadStale] = useState(false);
  const [agentNotice, setAgentNotice] = useState<AgentTabNotice | null>(null);
  const [notice, setNotice] = useState<GraphDocNotice | null>(null);
  // This window's view (2.3): which tab, which steps selected. Tagged with its thread so a view is
  // never saved under the next thread's key.
  const [view, setView] = useState<WindowView & { thread: string | null }>({ thread: null, active: null, selection: {} });

  const docRef = useRef<GraphDocV3 | null>(null);
  /** The server's document as last read or answered (null: none yet, or not readable). */
  const serverRef = useRef<GraphDocV3 | null>(null);
  /** The document version the server's document is (for the PUT fallback and the poll). */
  const versionRef = useRef(0);
  /** Ops not yet sent. */
  const queueRef = useRef<QueuedOp[]>([]);
  /** Ops sent and not yet answered (the request body is kept for a resend). */
  const inflightRef = useRef<Batch | null>(null);
  /** Ops the server refused (400): shown, never sent again; gone with the next adoption. */
  const heldRef = useRef<QueuedOp[]>([]);
  /** The empty tab shown for a thread with no document yet: written only once something is done to it. */
  const placeholderRef = useRef<QueuedOp | null>(null);
  /** Per tab: the server revision each field group of the local content is based on, and its epoch. */
  const syncedRef = useRef(new Map<string, Synced & { rev: number }>());
  const seqRef = useRef(0);
  const modeRef = useRef<"patch" | "put">(defaultChannel);
  // Told when a queued exclusion is dropped, by op number.
  const dropWaiters = useRef(new Map<number, (why: ExcludeDropReason) => void>());
  // The parameter keys the user has edited and no write has carried yet. A write
  // sends a copy; only what that copy held is dropped once the write is answered.
  const editedRef = useRef<Map<string, Map<string, Set<string>>>>(new Map());
  /** Bumped on every thread switch (and unmount): a result asked under another epoch is dropped. */
  const threadEpochRef = useRef(0);
  // Bumped when a save starts and when it ends: a poll that began before either
  // describes a document older than what this window has written.
  const saveEpochRef = useRef(0);
  const loadErrorRef = useRef(false);
  const flushingRef = useRef(false);
  const requeuedRef = useRef(false);
  /** FAILED: the last flush ended with its ops still unwritten (or refused). */
  const flushFailedRef = useRef(false);
  /** R1-N11: the one automatic retry after FAILED has been made. */
  const autoRetriedRef = useRef(false);
  /** How many times a fold dropped local edits (lost a conflict). */
  const droppedRef = useRef(0);
  /** The `droppedRef` count at the last write the backend took. */
  const droppedAckRef = useRef(0);
  const opIdConflictsRef = useRef(0);
  const flushTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const activeTabIdRef = useRef<string | null>(null);
  const viewRef = useRef(view);
  viewRef.current = view;
  const threadRef = useRef(threadId);
  threadRef.current = threadId;

  const hasPending = () => queueRef.current.length > 0 || inflightRef.current !== null;

  /** The document on screen: the server's with every unanswered, unsent and refused op played onto it. */
  const recompute = () => {
    const ops: QueuedOp[] = [
      ...(placeholderRef.current && !serverRef.current ? [placeholderRef.current] : []),
      // refused edits first: a later edit of the same fields (sent or not) shows over them
      ...heldRef.current,
      ...(inflightRef.current?.entries ?? []),
      ...queueRef.current,
    ];
    if (loadErrorRef.current) return;
    const next = !serverRef.current && ops.length === 0 ? null : replayOps(serverRef.current, ops);
    docRef.current = next;
    setDoc(next);
  };

  const panelOf = (tabId: string, hint?: GraphPanel): GraphPanel =>
    hint ??
    (Array.isArray(docRef.current?.tabs)
      ? (docRef.current!.tabs.find((t) => t && t.tab_id === tabId)?.panel ?? DEFAULT_PANEL)
      : DEFAULT_PANEL);

  const promotePlaceholder = () => {
    if (placeholderRef.current) {
      queueRef.current = [placeholderRef.current, ...queueRef.current];
      placeholderRef.current = null;
    }
  };

  /** Which field groups of which tabs have local ops waiting (sent or not): their base is not moved. */
  const pendingGroups = () => {
    const out = new Map<string, Set<FieldGroup | "*">>();
    for (const o of [...(inflightRef.current?.entries ?? []), ...queueRef.current]) {
      const set = out.get(opKey(o)) ?? new Set<FieldGroup | "*">();
      if (o.kind === "set") set.add(o.group);
      else if (o.kind === "create") set.add("*");
      out.set(opKey(o), set);
    }
    return out;
  };

  /** Take the server's revisions for every group this window has nothing waiting on. */
  const syncFrom = (server: GraphDocV3 | null) => {
    if (!server || !Array.isArray(server.tabs)) return;
    const pending = pendingGroups();
    for (const raw of server.tabs) {
      const t = raw as GraphTab & { rev?: unknown; epoch?: unknown };
      if (!t || typeof t.tab_id !== "string") continue;
      const key = tabKey(t.panel, t.tab_id);
      const pg = pending.get(key);
      const s = syncedRef.current.get(key) ?? { groups: {}, rev: 0 };
      const rev = asInt(t.rev);
      for (const g of GROUPS) if (!pg?.has(g) && !pg?.has("*")) s.groups[g] = rev;
      if (!pg) s.epoch = typeof t.epoch === "string" ? t.epoch : undefined;
      s.rev = rev;
      syncedRef.current.set(key, s);
    }
  };

  const serverTab = (server: GraphDocV3 | null, key: string) =>
    (server?.tabs ?? []).find((t) => t && tabKey(t.panel, t.tab_id) === key) as
      | (GraphTab & { rev?: unknown; epoch?: unknown })
      | undefined;

  const tellAgentTab = (server: GraphDocV3) => {
    const held = docRef.current;
    if (!held) return;
    const seen = new Set(held.tabs.map((x) => x && x.tab_id));
    const fresh = openTabs(server).find((x) => x.tab_id === server.agent_tab_id && !seen.has(x.tab_id));
    // the tab this window will show once the server's document is in (an empty canvas shows the agent's)
    const cur = activeTabIdRef.current;
    const willShow = cur && openTabs(server).some((t) => t.tab_id === cur) ? cur : resolveActiveTabId(server);
    if (fresh && fresh.tab_id !== willShow) setAgentNotice({ tabId: fresh.tab_id, title: fresh.title });
  };

  /** Take a server document in: the base of everything shown and of the next write. */
  const absorb = (server: GraphDocV3 | null, version: number, told: GraphDocNotice | null = null) => {
    const before = docRef.current;
    const active = activeTabIdRef.current;
    if (server) placeholderRef.current = null;
    serverRef.current = server;
    versionRef.current = version;
    syncFrom(server);
    recompute();
    let n = told;
    // R1-N12: the tab this window shows was closed elsewhere: pick another here, write nothing
    const after = docRef.current;
    if (active && before && after) {
      const wasOpen = openTabs(before).some((t) => t.tab_id === active);
      const nowClosed = closedTabsOf(after).find((t) => t.tab_id === active);
      if (wasOpen && nowClosed) {
        n = n ?? { kind: "closedElsewhere", tabId: active, title: nowClosed.title };
        const next = resolveActiveTabId(after);
        setView((v) => ({ ...v, active: next }));
      }
    }
    if (n) setNotice(n);
  };

  const editedSnapshot = (tabs?: Set<string>): EditedKeys => {
    const out: EditedKeys = {};
    for (const [tab, steps] of editedRef.current) {
      if (tabs && !tabs.has(tab)) continue;
      for (const [step, keys] of steps) {
        if (keys.size === 0) continue;
        (out[tab] ??= {})[step] = [...keys];
      }
    }
    return out;
  };
  const dropEdited = (sent: EditedKeys) => {
    for (const [tab, steps] of Object.entries(sent)) {
      for (const [step, keys] of Object.entries(steps)) {
        const held = editedRef.current.get(tab)?.get(step);
        for (const k of keys) held?.delete(k);
      }
    }
  };
  const markEdited = useCallback((tabId: string, stepId: string, keys: readonly string[]) => {
    if (keys.length === 0) return;
    const tab = editedRef.current.get(tabId) ?? new Map<string, Set<string>>();
    const held = tab.get(stepId) ?? new Set<string>();
    for (const k of keys) held.add(k);
    tab.set(stepId, held);
    editedRef.current.set(tabId, tab);
  }, []);

  const failed = (detail: string | null) => {
    flushFailedRef.current = true;
    setSaveError(true);
    setSaveErrorDetail(detail);
  };
  const cleared = () => {
    flushFailedRef.current = false;
    autoRetriedRef.current = false;
    // a refused edit still on screen keeps the mark and the server's words (review A-R1)
    if (heldRef.current.length > 0) return;
    setSaveError(false);
    setSaveErrorDetail(null);
  };

  /** Drop the unsent ops `match` names; an exclusion among them is handed back to its caller. */
  const dropQueued = (match: (o: QueuedOp) => boolean, why: ExcludeDropReason = "changed") => {
    const keep: QueuedOp[] = [];
    for (const o of queueRef.current) {
      if (!match(o)) {
        keep.push(o);
        continue;
      }
      if (o.kind === "exclude") {
        dropWaiters.current.get(o.n)?.(why);
        dropWaiters.current.delete(o.n);
      }
    }
    queueRef.current = keep;
  };

  /** A 200 or 409 answer to a PATCH: applied ops move their groups' base, conflicts are folded (2.5). */
  const settleAnswer = (batch: Extract<Batch, { mode: "patch" }>, ans: GraphDocPatchAnswer) => {
    const S = ans.doc ?? serverRef.current;
    for (const i of ans.applied ?? []) {
      const e = batch.entries[i];
      if (!e) continue;
      const key = opKey(e);
      const t = serverTab(S, key);
      if (!t) continue;
      const s = syncedRef.current.get(key) ?? { groups: {}, rev: 0 };
      const rev = asInt(t.rev);
      const epoch = typeof t.epoch === "string" ? t.epoch : undefined;
      if (e.kind === "set") {
        // A replay (lost answer) may come back after others wrote the same fields: the base moves only
        // when the server still holds what was sent (review B-R2); otherwise the next edit meets the
        // conflict instead of overwriting them.
        const replay = (ans.replayed ?? []).includes(i);
        if (!replay || Object.entries(e.fields).every(([f, v]) => sameJson((t as Record<string, unknown>)[f], v))) {
          s.groups[e.group] = rev;
        }
        // the refused edit of these fields is superseded by this stored one
        heldRef.current = heldRef.current.filter((o) => !(o.kind === "set" && opKey(o) === key && o.group === e.group));
        s.epoch = epoch;
      } else if (e.kind === "create") {
        for (const g of GROUPS) s.groups[g] = rev;
        s.epoch = epoch;
      } else if (e.kind === "exclude") {
        // only when this request was the one write since the revision last seen: then the server's
        // sample list is the one local edits were made on; otherwise keep the old base (a later edit
        // may then be reported as changed elsewhere, never written over someone else's)
        const old = serverTab(serverRef.current, key);
        const expected = old ? replayOps({ ...(serverRef.current as GraphDocV3), tabs: [old] }, [e]).tabs[0] : undefined;
        if (rev === s.rev + 1 && expected && sameJson((t as { samples?: unknown }).samples, (expected as { samples?: unknown }).samples)) {
          s.groups.inputs = rev;
        }
        dropWaiters.current.delete(e.n);
      }
      syncedRef.current.set(key, s);
    }
    droppedAckRef.current = droppedRef.current;
    let told: GraphDocNotice | null = null;
    const tell = (kind: GraphDocNotice["kind"], key: string, tabId: string) => {
      const title = serverTab(S, key)?.title ?? docRef.current?.tabs.find((t) => t && t.tab_id === tabId)?.title ?? tabId;
      told = told ?? { kind, tabId, title };
    };
    let dropped = false;
    for (const c of ans.conflicts ?? []) {
      const e = batch.entries[c.op];
      const w = batch.wire[c.op];
      if (!e || !w) continue;
      const key = opKey(e);
      let action = foldAction(w.op, c.reason);
      if (!action) {
        console.error("[graph-doc] a conflict outside the fold table (design 2.5): %s / %s", w.op, c.reason);
        action = e.kind === "exclude" ? "drop_exclusion" : e.kind === "create" ? "drop_tab_exists" : "drop_group";
      }
      switch (action) {
        case "drop_group":
          if (e.kind === "set") dropQueued((o) => o.kind === "set" && opKey(o) === key && o.group === e.group);
          else dropQueued((o) => o.kind === "set" && opKey(o) === key);
          tell("changed", key, e.tab_id);
          dropped = true;
          break;
        case "drop_tab_closed":
          dropQueued((o) => (o.kind === "set" || o.kind === "exclude") && opKey(o) === key);
          tell("closed", key, e.tab_id);
          dropped = true;
          break;
        case "drop_tab_exists":
          dropQueued((o) => opKey(o) === key);
          tell("exists", key, e.tab_id);
          dropped = true;
          break;
        case "drop_exclusion":
          if (e.kind === "exclude") {
            dropWaiters.current.get(e.n)?.("changed");
            dropWaiters.current.delete(e.n);
          }
          break;
        case "noop":
          break;
      }
    }
    if (dropped) droppedRef.current += 1;
    inflightRef.current = null;
    opIdConflictsRef.current = 0;
    dropEdited(batch.edited);
    cleared();
    if (S) tellAgentTab(S);
    absorb(S, typeof ans.version === "number" ? ans.version : versionRef.current, told);
  };

  /** 400/404: nothing was applied. The refused ops are kept on screen but never sent again; the rest go back. */
  const settleRejected = (batch: Extract<Batch, { mode: "patch" }>, res: GraphDocPatchResult) => {
    const bad = new Set(rejectedIndices(batch.wire, res.detail ?? "", res.code));
    const back: QueuedOp[] = [];
    let told: GraphDocNotice | null = null;
    batch.entries.forEach((e, i) => {
      if (!bad.has(i)) {
        back.push(e);
        return;
      }
      if (e.kind === "exclude") {
        dropWaiters.current.get(e.n)?.("givenUp");
        dropWaiters.current.delete(e.n);
      }
      if (res.code === "TAB_MISSING") {
        // the server has no such tab: it is not brought back (D10); what this window queued for it goes
        const key = opKey(e);
        told = told ?? { kind: "missing", tabId: e.tab_id, title: docRef.current?.tabs.find((t) => t && t.tab_id === e.tab_id)?.title ?? e.tab_id };
        dropQueued((o) => opKey(o) === key, "givenUp");
        heldRef.current = heldRef.current.filter((o) => opKey(o) !== key);
        if (serverRef.current) {
          serverRef.current = { ...serverRef.current, tabs: serverRef.current.tabs.filter((t) => !(t && tabKey(t.panel, t.tab_id) === key)) };
        }
      } else {
        heldRef.current.push(e);
      }
    });
    queueRef.current = [...back, ...queueRef.current];
    inflightRef.current = null;
    dropEdited(batch.edited);
    failed(res.detail ?? null);
    recompute();
    if (told) setNotice(told);
  };

  type Step = "done" | "again";

  const flushPatch = async (alive: () => boolean): Promise<Step> => {
    if (!inflightRef.current) {
      const len = batchLength(queueRef.current);
      if (len === 0) return "done";
      const entries = queueRef.current.slice(0, len);
      queueRef.current = queueRef.current.slice(len);
      const stepTabs = new Set(entries.flatMap((e) => (e.kind === "set" && e.group === "graph" && "steps" in e.fields ? [e.tab_id] : [])));
      const edited = editedSnapshot(stepTabs);
      const wire = entries.map((e) => toWire(e, newOpId(), syncedRef.current.get(opKey(e)), edited[e.tab_id]));
      inflightRef.current = {
        mode: "patch", entries, wire, edited,
        body: JSON.stringify({ thread_id: threadRef.current, ops: wire }),
      };
    }
    const batch = inflightRef.current;
    if (batch.mode !== "patch") return "again";
    let failures = 0;
    for (;;) {
      const res = await patchGraphDoc(batch.body);
      if (!alive()) return "done";
      switch (res.kind) {
        case "ok":
        case "conflict":
          settleAnswer(batch, res.answer!);
          return "done";
        case "rejected":
          settleRejected(batch, res);
          return "done";
        case "unsupported":
          modeRef.current = "put";
          queueRef.current = [...batch.entries, ...queueRef.current];
          inflightRef.current = null;
          return "again";
        case "op_id_conflict": {
          // A client bug: an op_id came back with other content. Said out loud; nothing is dropped:
          // the document is read again and the same ops go out with new ids.
          console.error("[graph-doc] the server refused a reused op_id (program error): %s", res.detail);
          queueRef.current = [...batch.entries, ...queueRef.current];
          inflightRef.current = null;
          opIdConflictsRef.current += 1;
          const read = await fetchGraphDoc(threadRef.current ?? "");
          if (!alive()) return "done";
          if (!read.failed) absorb(read.doc, read.version);
          if (opIdConflictsRef.current >= 2) {
            failed(res.detail ?? null);
            return "done";
          }
          return "again";
        }
        case "busy":
        case "failed":
          if (failures >= FLUSH_RETRY_DELAYS_MS.length) {
            failed(null);
            return "done";
          }
          await sleep(FLUSH_RETRY_DELAYS_MS[failures++]);
          if (!alive()) return "done";
          continue;
      }
    }
  };

  /** The old channel, for a backend without PATCH: the whole document with its version; 409 merges. */
  const flushPut = async (alive: () => boolean): Promise<Step> => {
    if (!inflightRef.current) {
      if (queueRef.current.length === 0) return "done";
      inflightRef.current = { mode: "put", entries: queueRef.current, edited: editedSnapshot() };
      queueRef.current = [];
    }
    const batch = inflightRef.current;
    let failures = 0;
    for (let attempt = 0; attempt < MAX_FLUSH_ATTEMPTS; attempt++) {
      const lost: Array<Extract<QueuedOp, { kind: "exclude" }>> = [];
      const payload = replayOps(serverRef.current, batch.entries, lost);
      for (const o of lost) {
        dropWaiters.current.get(o.n)?.("changed");
        dropWaiters.current.delete(o.n);
      }
      batch.entries = batch.entries.filter((o) => !lost.includes(o as never));
      let res: Awaited<ReturnType<typeof saveGraphDoc>>;
      try {
        res = await Promise.race([
          saveGraphDoc(threadRef.current ?? "", payload, versionRef.current, batch.edited),
          sleep(WRITE_LIMIT_MS).then(() => ({ ok: false, status: 0 })),
        ]);
      } catch {
        res = { ok: false };
      }
      if (!alive()) return "done";
      if (res.ok) {
        droppedAckRef.current = droppedRef.current;
        for (const o of batch.entries) if (o.kind === "exclude") dropWaiters.current.delete(o.n);
        inflightRef.current = null;
        dropEdited(batch.edited);
        cleared();
        absorb({ ...payload, ...(res.updated_at ? { updated_at: res.updated_at } : {}) }, res.version ?? versionRef.current);
        return "done";
      }
      if (res.status !== 409) {
        if (failures >= FLUSH_RETRY_DELAYS_MS.length) {
          failed(null);
          return "done";
        }
        await sleep(FLUSH_RETRY_DELAYS_MS[failures++]);
        if (!alive()) return "done";
        attempt -= 1; // a failed transport is not a lost write conflict
        continue;
      }
      if (res.doc) {
        if (res.doc) tellAgentTab(res.doc);
        absorb(res.doc, res.version ?? versionRef.current);
      }
    }
    // Still losing after three rounds: somebody is writing continuously. Take the server's document.
    console.warn("[graph-doc] lost %d write conflicts in a row; taking the server's document", MAX_FLUSH_ATTEMPTS);
    for (const o of batch.entries) {
      if (o.kind === "exclude") {
        dropWaiters.current.get(o.n)?.("givenUp");
        dropWaiters.current.delete(o.n);
      }
    }
    inflightRef.current = null;
    dropEdited(batch.edited);
    droppedRef.current += 1;
    recompute();
    // what was queued meanwhile is played onto the server's document and written next (DEC-103)
    if (queueRef.current.length > 0) return "again";
    failed(null);
    return "done";
  };

  const flush = useCallback(async (): Promise<void> => {
    if (!threadId || loadErrorRef.current) return;
    if (flushingRef.current) {
      requeuedRef.current = true;
      return;
    }
    if (!hasPending()) return;
    const epoch = threadEpochRef.current;
    const alive = () => epoch === threadEpochRef.current;
    flushingRef.current = true;
    flushFailedRef.current = false;
    saveEpochRef.current += 1;
    requeuedRef.current = false;
    try {
      for (let round = 0; round < 4; round++) {
        const step = modeRef.current === "patch" ? await flushPatch(alive) : await flushPut(alive);
        if (step === "done" || !alive()) break;
      }
    } finally {
      if (alive()) {
        flushingRef.current = false;
        saveEpochRef.current += 1;
        // what was queued meanwhile (or held back from this request) goes after the debounce
        if (!flushFailedRef.current && queueRef.current.length > 0) arm();
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [threadId]);
  const flushRef = useRef(flush);
  flushRef.current = flush;

  /** (Re)arm the debounced flush. */
  const arm = () => {
    if (loadErrorRef.current) return;
    if (flushTimer.current) clearTimeout(flushTimer.current);
    flushTimer.current = setTimeout(() => {
      flushTimer.current = null;
      void flushRef.current();
    }, DEBOUNCE_MS);
  };

  // 1) Initial restore.
  const restore = useCallback(async (id: string, isCancelled: () => boolean) => {
    const { doc: remote, version, failed: bad } = await fetchGraphDoc(id);
    if (isCancelled()) return;
    reportStartupItem("canvas", !bad);
    loadErrorRef.current = Boolean(bad);
    setLoadError(Boolean(bad));
    if (bad) {
      // Not "the server has no document": leave the state unset so nothing
      // is built on, or saved over, a graph we could not read.
      docRef.current = null;
      setDoc(null);
      setLoading(false);
      return;
    }
    if (!remote) {
      // No document yet: an empty tab is shown and only written once something is done to it.
      const t = makeEmptyTab("Untitled-1");
      placeholderRef.current = { kind: "create", n: ++seqRef.current, panel: t.panel, tab_id: t.tab_id, tab: t };
    }
    syncedRef.current = new Map();
    absorb(remote, version);
    setLoading(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    threadEpochRef.current += 1;
    if (flushTimer.current) clearTimeout(flushTimer.current);
    flushTimer.current = null;
    flushingRef.current = false;
    requeuedRef.current = false;
    flushFailedRef.current = false;
    autoRetriedRef.current = false;
    queueRef.current = [];
    inflightRef.current = null;
    heldRef.current = [];
    placeholderRef.current = null;
    serverRef.current = null;
    versionRef.current = 0;
    syncedRef.current = new Map();
    editedRef.current = new Map();
    modeRef.current = defaultChannel;
    docRef.current = null;
    setSaveError(false);
    setSaveErrorDetail(null);
    setReadStale(false);
    setAgentNotice(null);
    setNotice(null);
    setView({ thread: threadId ?? null, ...(threadId ? loadView(threadId) : { active: null, selection: {} }) });
    if (!threadId) {
      // 没有打开会话：画布就是空画布，没有可加载的文档，渲染出来即算画布就绪（启动记录里标 no_thread）
      reportStartupItem("canvas", true, "no_thread");
      loadErrorRef.current = false;
      setLoadError(false);
      setDoc(null);
      setLoading(false);
      return;
    }
    let cancelled = false;
    setLoading(true);
    void restore(threadId, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [threadId, restore]);

  const retryLoad = useCallback(async () => {
    if (!threadId) return;
    setLoading(true);
    await restore(threadId, () => false);
  }, [threadId, restore]);

  const retrySave = useCallback(async () => {
    if (!hasPending()) {
      // nothing left to send (what was refused is not sent again): back to the server's document
      heldRef.current = [];
      cleared();
      recompute();
      return;
    }
    await flush();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [flush]);
  const retrySaveRef = useRef(retrySave);
  retrySaveRef.current = retrySave;

  // R1-N11: the first sign the backend is back (a successful read, the browser going online)
  // retries a FAILED save once; a failure after that stays FAILED until the user acts.
  const autoRetry = () => {
    if (!flushFailedRef.current || autoRetriedRef.current || flushingRef.current) return false;
    autoRetriedRef.current = true;
    void retrySaveRef.current();
    return true;
  };
  useEffect(() => {
    const onOnline = () => { autoRetry(); };
    window.addEventListener("online", onOnline);
    return () => window.removeEventListener("online", onOnline);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 1b) Real-time sync: adopt a newer server document only when nothing of this window is waiting.
  const prevNudgeRef = useRef(nudge);
  useEffect(() => {
    if (!threadId) return;
    let cancelled = false;
    let failures = 0;
    const tick = async () => {
      const epoch = threadEpochRef.current;
      const se = saveEpochRef.current;
      const { doc: remote, version, failed: bad } = await fetchGraphDoc(threadId);
      if (cancelled || epoch !== threadEpochRef.current) return;
      // A save is under way (or has run since this read began): what came back
      // is older than what this window holds. The next poll sees the result.
      if (flushingRef.current || se !== saveEpochRef.current) return;
      if (bad) {
        failures += 1;
        if (failures >= READ_STALE_AFTER_FAILURES) setReadStale(true);
        return;
      }
      failures = 0;
      setReadStale(false);
      if (loadErrorRef.current) return; // a poll never stands in for the failed first read
      if (autoRetry()) return;
      if (!remote || hasPending() || flushFailedRef.current) return;
      const newer = version > versionRef.current ||
        (version === versionRef.current && remote.updated_at !== serverRef.current?.updated_at);
      if (!newer) return;
      tellAgentTab(remote);
      if (heldRef.current.length > 0) {
        heldRef.current = [];
        cleared();
      }
      absorb(remote, version);
    };
    // Immediate refetch only when `nudge` actually changed (stream activity) —
    // not on mount / threadId change, which the restore effect already covers.
    if (prevNudgeRef.current !== nudge) {
      prevNudgeRef.current = nudge;
      void tick();
    }
    const id = setInterval(() => { if (!document.hidden) void tick(); }, POLL_MS); // paused while hidden
    return () => {
      cancelled = true;
      clearInterval(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [threadId, nudge]);

  // Manual refresh: force-adopt the backend's current document, dropping any
  // unflushed local edit (the user is explicitly asking for the backend's truth).
  const adoptRemote = useCallback((remote: GraphDocV3, version: number) => {
    queueRef.current = [];
    heldRef.current = [];
    editedRef.current = new Map();
    loadErrorRef.current = false;
    setLoadError(false);
    cleared();
    absorb(remote, version);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const refetch = useCallback(async () => {
    if (!threadId) return;
    const { doc: remote, version } = await fetchGraphDoc(threadId);
    if (!remote) return;
    adoptRemote(remote, version);
  }, [threadId, adoptRemote]);

  /** A run's last check, independent of what the save path believes: read the stored graph again and
   *  compare the tab's manifest reference and exclusions with what is on screen. A difference is
   *  never run; the screen is refreshed to the stored content instead. */
  const verifyStored = useCallback(
    async (tabId: string): Promise<{ ok: boolean; version: number; adopted: boolean }> => {
      const bad = { ok: false, version: versionRef.current, adopted: false };
      if (!threadId) return bad;
      const epoch = saveEpochRef.current;
      const { doc: remote, version, failed: unread } = await fetchGraphDoc(threadId);
      if (unread || !remote) return bad;
      // an edit that is not stored yet is a difference too, but nothing is refreshed over it; a save
      // that ran since the read began makes the snapshot older than this window, so it is dropped
      if (hasPending() || flushingRef.current || epoch !== saveEpochRef.current) return { ...bad, version };
      const sig = (d: GraphDocV3 | null | undefined) => {
        const sm = d?.tabs?.find((t) => t && t.tab_id === tabId)?.samples;
        return sm ? JSON.stringify([sm.manifest_id, sm.version, [...(sm.excluded ?? [])].sort()]) : "none";
      };
      if (!remote.tabs?.some((t) => t && t.tab_id === tabId) || sig(remote) !== sig(docRef.current)) {
        adoptRemote(remote, version);
        return { ok: false, version, adopted: true };
      }
      // Nothing of the sync state is touched: the version is this one request's, not the next write's base.
      return { ok: true, version, adopted: false };
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [threadId, adoptRemote],
  );

  const saveNow = useCallback(async () => {
    const droppedBefore = droppedRef.current;
    const isDropped = () => droppedRef.current !== droppedBefore && droppedAckRef.current !== droppedRef.current;
    const work = (async () => {
      // an edit made this very tick may not have reached the queue yet
      await sleep(0);
      if (loadErrorRef.current) return { ok: false, version: versionRef.current, dropped: false };
      // FAILED: answered at once; asking again is the user's "retry"
      if (flushFailedRef.current && !flushingRef.current) return { ok: false, version: versionRef.current, dropped: false };
      for (;;) {
        while (flushingRef.current) await sleep(20);
        if (!hasPending() || flushFailedRef.current) break;
        if (flushTimer.current) {
          clearTimeout(flushTimer.current);
          flushTimer.current = null;
        }
        await flush();
        if (flushFailedRef.current) break;
      }
      const dropped = isDropped();
      return {
        ok: !hasPending() && !flushingRef.current && !flushFailedRef.current && heldRef.current.length === 0 && !dropped,
        version: versionRef.current,
        dropped,
      };
    })();
    // The limit covers the whole wait, `await flush()` included.
    const limit = new Promise<{ ok: boolean; version: number; dropped: boolean }>((resolve) =>
      setTimeout(() => resolve({ ok: false, version: versionRef.current, dropped: isDropped() }), SAVE_NOW_LIMIT_MS),
    );
    return Promise.race([work, limit]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [flush]);

  const patchTab = useCallback((tabId: string, patch: TabPatch) => {
    if (loadErrorRef.current || !docRef.current) return;
    const { selection, ...content } = patch as TabPatch & { selection?: string[] };
    if (selection !== undefined) {
      setView((v) => (sameList(v.selection[tabId], selection) ? v : { ...v, selection: { ...v.selection, [tabId]: [...selection] } }));
    }
    if (!Object.keys(content).some((k) => k in GROUP_OF)) return;
    promotePlaceholder();
    queueRef.current = enqueueFields(queueRef.current, panelOf(tabId), tabId, content, () => ++seqRef.current);
    recompute();
    arm();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // P3-D2 (P5): samples into a tab's exclusion list as an operation of its own, conditional on the
  // manifest version the run was made from (DEC-098). The local document shows it at once.
  const excludeSamples = useCallback(
    (tabId: string, samples: readonly string[], run: { manifest_id: string; version: number }): Promise<ExcludeQueued> => {
      const never = new Promise<ExcludeDropReason>(() => {});
      if (loadErrorRef.current || !docRef.current) return Promise.resolve({ outcome: "changed", dropped: never });
      const tab = docRef.current.tabs.find((t) => t && t.tab_id === tabId);
      const sm = (tab as { samples?: { manifest_id?: string; version?: number } } | undefined)?.samples;
      if (!tab || !sm || sm.manifest_id !== run.manifest_id || sm.version !== run.version) {
        return Promise.resolve({ outcome: "changed", dropped: never });
      }
      promotePlaceholder();
      const n = ++seqRef.current;
      const dropped = new Promise<ExcludeDropReason>((r) => dropWaiters.current.set(n, r));
      queueRef.current = [...queueRef.current, { kind: "exclude", n, panel: tab.panel, tab_id: tabId, samples: [...samples], run }];
      recompute();
      arm();
      return Promise.resolve({ outcome: "queued", dropped });
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  const addTab = useCallback((init?: Partial<GraphTab>) => {
    const newId = init?.tab_id ?? makeTabId();
    if (loadErrorRef.current) return newId;
    const base = docRef.current;
    const count = (base?.tabs ?? []).filter((t) => t && typeof t.title === "string" && t.title.startsWith("Untitled-")).length + 1;
    const { selection, ...rest } = (init ?? {}) as Partial<GraphTab>;
    const tab: GraphTab = { ...makeEmptyTab(init?.title ?? `Untitled-${count}`), ...rest, tab_id: newId, selection: [] };
    promotePlaceholder();
    queueRef.current = [...queueRef.current, { kind: "create", n: ++seqRef.current, panel: tab.panel, tab_id: newId, tab }];
    setView((v) => ({ ...v, active: newId, selection: selection ? { ...v.selection, [newId]: [...selection] } : v.selection }));
    recompute();
    arm();
    return newId;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const closeTab = useCallback((tabId: string, panelHint?: GraphPanel) => {
    const prev = docRef.current;
    if (!prev || loadErrorRef.current) return;
    const panel = panelOf(tabId, panelHint);
    const before = openTabs(prev);
    const idx = before.findIndex((t) => t.tab_id === tabId && t.panel === panel);
    if (idx < 0) return;
    promotePlaceholder();
    queueRef.current = [...queueRef.current, { kind: "close", n: ++seqRef.current, panel, tab_id: tabId, at: new Date().toISOString() }];
    const remaining = before.filter((_, i) => i !== idx);
    let nextActive = activeTabIdRef.current;
    if (activeTabIdRef.current === tabId) nextActive = remaining[Math.max(0, idx - 1)]?.tab_id ?? null;
    if (remaining.length === 0) {
      // Never zero open tabs: the canvas always has something to be.
      const fresh = makeEmptyTab("Untitled-1");
      queueRef.current = [...queueRef.current, { kind: "create", n: ++seqRef.current, panel: fresh.panel, tab_id: fresh.tab_id, tab: fresh }];
      nextActive = fresh.tab_id;
    }
    setView((v) => ({ ...v, active: nextActive }));
    recompute();
    arm();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const reopenTab = useCallback((tabId: string, activate: boolean = true, panelHint?: GraphPanel) => {
    const prev = docRef.current;
    if (!prev || loadErrorRef.current) return;
    const panel = panelOf(tabId, panelHint);
    if (!closedTabsOf(prev).some((t) => t.tab_id === tabId && t.panel === panel)) return;
    promotePlaceholder();
    queueRef.current = [...queueRef.current, { kind: "reopen", n: ++seqRef.current, panel, tab_id: tabId, at: "" }];
    if (activate) setView((v) => ({ ...v, active: tabId }));
    recompute();
    arm();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const renameTab = useCallback(
    (tabId: string, title: string) => {
      // A name the user typed is theirs: the agent stops retitling the tab.
      patchTab(tabId, { title, title_by: "user" });
    },
    [patchTab],
  );

  /** Which graph this window shows: its own business, never written (2.3). */
  const setActiveTabId = useCallback((id: string) => {
    setView((v) => (v.active === id ? v : { ...v, active: id }));
  }, []);

  // Flush on unmount to avoid losing in-flight edits (best effort: the answer is not waited for).
  useEffect(() => {
    return () => {
      if (flushTimer.current) {
        clearTimeout(flushTimer.current);
        flushTimer.current = null;
        void flushRef.current();
      }
    };
  }, []);

  // The window's selection on each tab (2.3): the stored `selection` field is read-only now.
  const shown = useMemo<GraphDocV3 | null>(() => {
    if (!doc || !Array.isArray(doc.tabs)) return doc;
    let changed = false;
    const tabs = doc.tabs.map((t) => {
      if (!t || typeof t !== "object" || typeof t.tab_id !== "string") return t;
      const sel = view.selection[t.tab_id] ?? [];
      if (sameList(t.selection, sel)) return t;
      changed = true;
      return { ...t, selection: sel };
    });
    return changed ? { ...doc, tabs } : doc;
  }, [doc, view.selection]);

  const tabs = useMemo(() => openTabs(shown), [shown]);
  const closedTabs = useMemo(() => closedTabsOf(shown), [shown]);
  const activeTabId = useMemo(() => {
    if (!shown) return null;
    if (view.active && tabs.some((t) => t.tab_id === view.active)) return view.active;
    return resolveActiveTabId(shown);
  }, [shown, tabs, view.active]);
  activeTabIdRef.current = activeTabId;

  // Remember the view in this window (per thread) and say it to the chat (2.3a).
  useEffect(() => {
    if (!threadId || view.thread !== threadId) return;
    saveView(threadId, { active: activeTabId ?? view.active, selection: view.selection });
  }, [threadId, view, activeTabId]);
  useEffect(() => {
    if (!threadId || loading) return;
    const tab = activeTabId ? tabs.find((t) => t.tab_id === activeTabId) : undefined;
    publishHint(threadId, tab ? { panel: tab.panel, tab_id: tab.tab_id, selection: [...(view.selection[tab.tab_id] ?? [])] } : null);
  }, [threadId, loading, activeTabId, tabs, view.selection]);

  const dismissAgentNotice = useCallback(() => setAgentNotice(null), []);
  const dismissNotice = useCallback(() => setNotice(null), []);

  return {
    doc: shown,
    tabs,
    closedTabs,
    activeTabId,
    setActiveTabId,
    reopenTab,
    agentNotice,
    dismissAgentNotice,
    notice,
    dismissNotice,
    readStale,
    patchTab,
    excludeSamples,
    markEdited,
    addTab,
    closeTab,
    renameTab,
    refetch,
    loading,
    loadError,
    retryLoad,
    saveError,
    saveErrorDetail,
    retrySave,
    saveNow,
    verifyStored,
  };
}
