// Pure logic and refresh helpers for thread activity v2 state, SSE push, notifications, read state, and backoff.

export type ThreadState = "running" | "waiting_background" | "waiting_approval" | "ended";

export interface ActivityEntry {
  status?: "busy" | "interrupted" | "error";
  state?: ThreadState;
  wake_pending?: boolean;
  jobs?: number;
  autosearch?: number;
  done_at?: string;
  jobs_last?: string;
  autosearch_last?: string;
}

export type ActivityMap = Record<string, ActivityEntry>;

export interface FocusSegment {
  seq?: number;
  run_id: string | null;
  kind: string | null;
  started_at?: string | null;
  ended_at?: string | null;
  exit?: string | null;
  exit_code?: string | null;
  cause?: string | null;
}

export interface FocusActiveRun {
  run_id: string;
  kind: string;
  started_at: string | null;
}

export interface FocusJob {
  id: string;
  kind: "workflow" | "conversion" | "autosearch" | string;
  label?: string | null;
  state: string;
  error_code?: string | null;
  submitted_at?: string | null;
  started_at?: string | null;
  backgrounded_at?: string | null;
  ended_at?: string | null;
  request_id?: string | null;
  will_wake?: boolean;
}

export interface FocusAttention {
  id: string;
  source: string;
  kind: string;
  facts: Record<string, unknown>;
  actions: string[];
}

export interface FocusEntry {
  thread_id: string;
  state: ThreadState;
  request_id?: string | null;
  run_status?: "pending" | "running";
  segment: FocusSegment | null;
  active_run: FocusActiveRun | null;
  jobs: FocusJob[];
  wake: { pending: boolean; job_ids?: string[] };
  goal?: { version?: string | number | null; status?: string | null } | null;
  attention?: FocusAttention | null;
  done_at?: string;
  jobs_last?: string;
  autosearch_last?: string;
}

export interface ThreadRunState {
  state: ThreadState;
  exit: string | null;
  exitCode: string | null;
  jobs: FocusJob[];
  wakePending: boolean;
}

export interface ActivityResponse {
  version?: number;
  now: string;
  threads: ActivityMap;
  focus?: FocusEntry | null;
}

export interface ThreadEventMessage {
  version?: number;
  thread_id?: string;
  topic?: string;
  gap?: boolean;
}

export interface FocusMarker {
  runId: string | null;
  endedAt: string | null;
  doneAt: string | null;
}

export type RowState = "approval" | "running" | "error" | "unread" | "idle";

export const DEFAULT_THREAD_RUN_STATE: ThreadRunState = {
  state: "ended",
  exit: null,
  exitCode: null,
  jobs: [],
  wakePending: false,
};

export const isRunning = (e?: ActivityEntry): boolean => {
  if (!e) return false;
  if (e.state) return e.state === "running" || e.state === "waiting_background";
  return e.status === "busy" || (e.jobs ?? 0) > 0 || (e.autosearch ?? 0) > 0;
};

export function mergeActivity(prev: ActivityMap, delta: ActivityMap, full: boolean): ActivityMap {
  if (full) return { ...delta };
  const out: ActivityMap = {};
  for (const [id, e] of Object.entries(prev)) {
    const settled: ActivityEntry = {};
    if (e.status === "error") settled.status = "error";
    if (e.done_at) settled.done_at = e.done_at;
    if (e.jobs_last) settled.jobs_last = e.jobs_last;
    if (e.autosearch_last) settled.autosearch_last = e.autosearch_last;
    out[id] = settled;
  }
  for (const [id, e] of Object.entries(delta)) out[id] = e;
  return out;
}

export function rowState(e: ActivityEntry | undefined, readAt: string | undefined): RowState {
  if (!e) return "idle";
  if (e.state === "waiting_approval" || (!e.state && e.status === "interrupted")) return "approval";
  if (isRunning(e)) return "running";
  if (e.status === "error") return "error";
  if (e.done_at && readAt && e.done_at > readAt) return "unread";
  return "idle";
}

export type ActivityEventKind = "approval" | "error" | "autosearchInterrupted" | "autosearchDone" | "done";

export interface ActivityEvent {
  threadId: string;
  kind: ActivityEventKind;
}

const PRIORITY: ActivityEventKind[] = ["approval", "error", "autosearchInterrupted", "autosearchDone", "done"];

function entryWasWaitingApproval(e: ActivityEntry): boolean {
  return e.state === "waiting_approval" || e.status === "interrupted";
}

function entryWasBusy(e: ActivityEntry): boolean {
  if (e.state) return e.state === "running" || e.state === "waiting_background";
  return e.status === "busy";
}

function autosearchTransition(p: ActivityEntry, n: ActivityEntry): ActivityEventKind | null {
  if ((n.autosearch ?? 0) >= (p.autosearch ?? 0)) return null;
  return n.autosearch_last === "COMPLETED" ? "autosearchDone" : "autosearchInterrupted";
}

function classifyEntryTransition(p: ActivityEntry, n: ActivityEntry): ActivityEventKind | null {
  const kinds: ActivityEventKind[] = [];
  if (entryWasWaitingApproval(n) && !entryWasWaitingApproval(p)) kinds.push("approval");
  if (entryWasBusy(p) && !entryWasBusy(n) && !entryWasWaitingApproval(n)) {
    kinds.push(n.status === "error" ? "error" : "done");
  }
  if ((p.jobs ?? 0) > 0 && !(n.jobs ?? 0)) kinds.push(n.jobs_last === "FAILED" ? "error" : "done");
  const autoKind = autosearchTransition(p, n);
  if (autoKind) kinds.push(autoKind);
  return PRIORITY.find((k) => kinds.includes(k)) ?? null;
}

export function activityEvents(prev: ActivityMap, next: ActivityMap): ActivityEvent[] {
  const out: ActivityEvent[] = [];
  for (const [id, n] of Object.entries(next)) {
    const p = prev[id];
    if (!p) continue;
    const kind = classifyEntryTransition(p, n);
    if (kind) out.push({ threadId: id, kind });
  }
  return out;
}

// Equal-jitter exponential backoff in [0.5, 1.0] * min(60s, 3s * 2^attempt) avoids synchronized reconnect bursts.
export function backoffDelay(attempt: number, random: () => number = Math.random): number {
  const cap = Math.min(60_000, 3_000 * 2 ** Math.min(Math.max(attempt, 0), 5));
  return cap * (0.5 + random() / 2);
}

export function activityPollDelay(opts: { visible: boolean; waitingBackground: boolean }): number {
  if (opts.waitingBackground) return 3_000;
  if (!opts.visible) return 30_000;
  return 15_000;
}

export function needsBackgroundPolling(focus: FocusEntry | null, snapshot: ActivityMap): boolean {
  if (focus && (focus.state === "waiting_background" || focus.wake?.pending)) return true;
  return Object.values(snapshot).some((e) => e.state === "waiting_background" || e.wake_pending === true);
}

export function deriveThreadRunState(focus: FocusEntry | null | undefined): ThreadRunState {
  if (!focus) return DEFAULT_THREAD_RUN_STATE;
  return {
    state: focus.state ?? "ended",
    exit: focus.segment?.exit ?? null,
    exitCode: focus.segment?.exit_code ?? null,
    jobs: focus.jobs ?? [],
    wakePending: Boolean(focus.wake?.pending),
  };
}

export function countRunningJobs(jobs: readonly FocusJob[]): number {
  let count = 0;
  for (const job of jobs) if (job.state === "QUEUED" || job.state === "RUNNING") count += 1;
  return count;
}

export function countRunningAutosearch(jobs: readonly FocusJob[]): number {
  let count = 0;
  for (const job of jobs) if (job.kind === "autosearch" && job.state === "RUNNING") count += 1;
  return count;
}

export function hasJobStatusTransition(nextJobs: readonly FocusJob[], prevJobs: readonly FocusJob[] | undefined): boolean {
  if (!prevJobs) return false;
  if (nextJobs.length !== prevJobs.length) return true;
  const prevById = new Map(prevJobs.map((j) => [j.id, j.state]));
  return nextJobs.some((job) => prevById.get(job.id) !== job.state);
}

function markerFromFocus(focus: FocusEntry): FocusMarker {
  return {
    runId: focus.segment?.run_id ?? null,
    endedAt: focus.segment?.ended_at ?? null,
    doneAt: focus.done_at ?? null,
  };
}

function hasDoneAdvanced(prevDoneAt: string | null, nextDoneAt: string | null): boolean {
  if (!nextDoneAt) return false;
  return prevDoneAt === null || nextDoneAt > prevDoneAt;
}

function hasSegmentProgressed(
  prevMarker: FocusMarker,
  nextMarker: FocusMarker,
  segment: FocusSegment | null,
): boolean {
  if (!segment?.ended_at || !segment.run_id) return false;
  return nextMarker.runId !== prevMarker.runId || nextMarker.endedAt !== prevMarker.endedAt;
}

function shouldRefreshWakeHistory(args: {
  prevMarker: FocusMarker | null;
  nextMarker: FocusMarker;
  focus: FocusEntry;
  joinedRunIds: Set<string>;
  streamedRunIds: Set<string>;
}): boolean {
  const { prevMarker, nextMarker, focus, joinedRunIds, streamedRunIds } = args;
  if (!prevMarker) return false;
  const segRunId = focus.segment?.run_id ?? null;
  if (segRunId && (joinedRunIds.has(segRunId) || streamedRunIds.has(segRunId))) return false;
  const changed =
    hasSegmentProgressed(prevMarker, nextMarker, focus.segment) ||
    hasDoneAdvanced(prevMarker.doneAt, nextMarker.doneAt);
  if (!changed) return false;
  if (segRunId) streamedRunIds.add(segRunId);
  return true;
}

export function computeFocusAction(opts: {
  focus: FocusEntry | null | undefined;
  isLoading: boolean;
  joinedRunIds: Set<string>;
  streamedRunIds: Set<string>;
  prevMarker: FocusMarker | null;
}): { joinRunId: string | null; refreshHistory: boolean; nextMarker: FocusMarker | null } {
  const { focus, isLoading, joinedRunIds, streamedRunIds, prevMarker } = opts;
  if (!focus) return { joinRunId: null, refreshHistory: false, nextMarker: prevMarker };

  let joinRunId: string | null = null;
  const activeRunId = focus.active_run?.run_id;
  if (activeRunId && !isLoading && !joinedRunIds.has(activeRunId)) {
    joinedRunIds.add(activeRunId);
    joinRunId = activeRunId;
  }

  const nextMarker = markerFromFocus(focus);
  const refreshHistory = shouldRefreshWakeHistory({
    prevMarker,
    nextMarker,
    focus,
    joinedRunIds,
    streamedRunIds,
  });
  return { joinRunId, refreshHistory, nextMarker };
}

export function parseThreadEventMessage(raw: string): ThreadEventMessage | null {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const obj = parsed as Record<string, unknown>;
    return {
      version: typeof obj.version === "number" ? obj.version : undefined,
      thread_id: typeof obj.thread_id === "string" ? obj.thread_id : undefined,
      topic: typeof obj.topic === "string" ? obj.topic : undefined,
      gap: obj.gap === true,
    };
  } catch {
    return null;
  }
}

export function buildActivityUrl(opts: { graphId: string; since: string | null; threadId: string | null }): string {
  const params = new URLSearchParams();
  if (opts.graphId) params.set("graph_id", opts.graphId);
  if (opts.since) params.set("since", opts.since);
  if (opts.threadId) params.set("thread_id", opts.threadId);
  const qs = params.toString();
  return qs ? `/api/thread-activity?${qs}` : "/api/thread-activity";
}

export interface RefreshOpts {
  full?: boolean;
  includeFocus?: boolean;
  topic?: string;
}

export interface TransportDeps {
  graphId: string;
  getThreadId: () => string | null;
  viewingWindow: () => boolean;
  snapRef: { current: ActivityMap };
  readRef: { current: ReadMap };
  focusRef: { current: FocusEntry | null };
  nowRef: { current: string | null };
  sinceRef: { current: string | null };
  versionRef: { current: number | null };
  polledRef: { current: boolean };
  commitRead: (next: ReadMap) => void;
  markRead: (id: string) => void;
  setSnapshot: (next: ActivityMap) => void;
  handleFocusUpdate: (focus: FocusEntry, expectedThreadId: string, topic?: string) => void;
  announce: (events: ActivityEvent[]) => void;
  bumpJobs: () => void;
  bumpGoal: () => void;
  onServerNow?: (now: string) => void;
  kickFocusRef: { current: () => void };
}

/** Signed offset (server - local) in milliseconds for elapsed timer skew correction. */
export function computeClockOffsetMs(serverNow: string | null | undefined, localNowMs = Date.now()): number {
  const parsed = serverNow ? Date.parse(serverNow) : Number.NaN;
  return Number.isFinite(parsed) ? parsed - localNowMs : 0;
}

export interface TransportRuntime {
  stopped: boolean;
  inflight: boolean;
  queued: RefreshOpts | null;
  es: EventSource | null;
  pollingMode: boolean;
  wasDisconnected: boolean;
  sseFailures: number;
  lastFullAt: number;
  lastFetchedAt: number;
  pollTimer: ReturnType<typeof setTimeout> | undefined;
  graceTimer: ReturnType<typeof setTimeout> | undefined;
  silenceTimer: ReturnType<typeof setTimeout> | undefined;
  reconnectTimer: ReturnType<typeof setTimeout> | undefined;
  schedulePoll?: () => void;
}

const FULL_EVERY_MS = 5 * 60_000;

function markActiveViewingRead(a: { nextRead: ReadMap; next: ActivityMap; active: string | null; viewing: boolean; now: string }): ReadMap {
  if (!a.active || !a.viewing) return a.nextRead;
  const done = a.next[a.active]?.done_at;
  const at = done && done > a.now ? done : a.now;
  return a.nextRead[a.active] && a.nextRead[a.active] >= at ? a.nextRead : { ...a.nextRead, [a.active]: at };
}

function applyActivityResponse(args: {
  body: ActivityResponse;
  full: boolean;
  includeFocus: boolean;
  targetThread: string | null;
  topic?: string;
  deps: TransportDeps;
  rt: TransportRuntime;
}): void {
  const { body, full, includeFocus, targetThread, topic, deps, rt } = args;
  const prev = deps.snapRef.current;
  const next = mergeActivity(prev, body.threads ?? {}, full);
  deps.snapRef.current = next;
  deps.nowRef.current = body.now;
  deps.sinceRef.current = body.now;
  deps.onServerNow?.(body.now);
  rt.lastFetchedAt = Date.now();
  if (typeof body.version === "number") deps.versionRef.current = body.version;
  if (full) rt.lastFullAt = Date.now();
  deps.polledRef.current = true;
  deps.setSnapshot(next);

  const active = deps.getThreadId();
  const viewing = deps.viewingWindow();
  deps.commitRead(markActiveViewingRead({ nextRead: reconcileRead(deps.readRef.current, next, full, body.now), next, active, viewing, now: body.now }));

  if (includeFocus && body.focus && targetThread) deps.handleFocusUpdate(body.focus, targetThread, topic);
  const events = activityEvents(prev, next).filter((e) => !(viewing && e.threadId === active));
  if (events.length) deps.announce(events);
}

function isVersionJumped(prevVer: number | null, msg: ThreadEventMessage): boolean {
  if (msg.gap) return true;
  return prevVer !== null && typeof msg.version === "number" && msg.version > prevVer + 1;
}

export function parseAndHandleSse(args: {
  raw: string;
  deps: TransportDeps;
  resetSilenceWatch: () => void;
  refreshActivity: (opts: RefreshOpts) => Promise<void>;
}): void {
  const { raw, deps, resetSilenceWatch, refreshActivity } = args;
  resetSilenceWatch();
  const msg = parseThreadEventMessage(raw);
  if (!msg) return;
  if (!msg.thread_id && !msg.gap) {
    if (typeof msg.version === "number" && deps.versionRef.current === null) deps.versionRef.current = msg.version;
    return;
  }
  const jumped = isVersionJumped(deps.versionRef.current, msg);
  if (typeof msg.version === "number") deps.versionRef.current = msg.version;
  const isCurrent = msg.thread_id === deps.getThreadId();
  if (isCurrent && msg.topic === "jobs") deps.bumpJobs();
  if (isCurrent && msg.topic === "goal") deps.bumpGoal();
  void refreshActivity({ full: jumped, includeFocus: isCurrent || jumped, topic: msg.topic });
}

function mergeQueuedRefresh(queued: RefreshOpts | null, opts: RefreshOpts): RefreshOpts {
  return {
    full: Boolean(queued?.full || opts.full),
    includeFocus: Boolean(queued?.includeFocus || opts.includeFocus),
    topic: opts.topic ?? queued?.topic,
  };
}

async function fetchActivityJson(url: string): Promise<ActivityResponse> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as ActivityResponse;
}

export async function performActivityRefresh(args: {
  opts: RefreshOpts;
  deps: TransportDeps;
  rt: TransportRuntime;
  resetSilenceWatch: () => void;
}): Promise<void> {
  const { opts, deps, rt, resetSilenceWatch } = args;
  if (rt.stopped) return;
  if (rt.inflight) {
    rt.queued = mergeQueuedRefresh(rt.queued, opts);
    return;
  }
  rt.inflight = true;
  const targetThread = deps.getThreadId();
  const includeFocus = Boolean(opts.includeFocus && targetThread);
  const periodicFull = Date.now() - rt.lastFullAt >= FULL_EVERY_MS;
  const full = Boolean(opts.full || periodicFull || deps.sinceRef.current === null);
  if (full) deps.sinceRef.current = null;
  try {
    const url = buildActivityUrl({ graphId: deps.graphId, since: deps.sinceRef.current, threadId: includeFocus ? targetThread : null });
    const body = await fetchActivityJson(url);
    if (!rt.stopped) {
      applyActivityResponse({ body, full, includeFocus, targetThread, topic: opts.topic, deps, rt });
      resetSilenceWatch();
      if (rt.pollingMode && rt.pollTimer === undefined) rt.schedulePoll?.();
    }
  } catch {
    // Backoff and fallback recover from transient failures.
  } finally {
    rt.inflight = false;
    const nextQueued = rt.queued;
    rt.queued = null;
    if (!rt.stopped && nextQueued) void performActivityRefresh({ opts: nextQueued, deps, rt, resetSilenceWatch });
  }
}

// ── Read markers and notification preferences ──
const READ_KEY = "msryzen.threadActivity.read.v1";
const NOTIFY_KEY = "msryzen.notify.v1";

export type ReadMap = Record<string, string>;

export function loadRead(): ReadMap {
  try {
    const raw = window.localStorage.getItem(READ_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : {};
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    return Object.fromEntries(Object.entries(parsed as Record<string, unknown>).filter((kv): kv is [string, string] => typeof kv[1] === "string"));
  } catch {
    return {};
  }
}

export function saveRead(read: ReadMap): void {
  try {
    window.localStorage.setItem(READ_KEY, JSON.stringify(read));
  } catch {
    // Ignore storage quota errors.
  }
}

export function reconcileRead(read: ReadMap, snapshot: ActivityMap, full: boolean, now: string): ReadMap {
  let out = read;
  const edit = () => (out === read ? (out = { ...read }) : out);
  for (const [id, e] of Object.entries(snapshot)) {
    if (out[id] !== undefined) continue;
    const base = isRunning(e) || entryWasWaitingApproval(e) ? now : e.done_at;
    if (base) edit()[id] = base;
  }
  if (full) for (const id of Object.keys(out)) if (!(id in snapshot)) delete edit()[id];
  return out;
}

export interface NotifySettings {
  system: boolean;
  showTitle: boolean;
}

export const DEFAULT_NOTIFY: NotifySettings = { system: false, showTitle: true };
export const SHELL_DEFAULT_NOTIFY: NotifySettings = { system: true, showTitle: true };

export function loadNotify(fallback: NotifySettings = DEFAULT_NOTIFY): NotifySettings {
  try {
    const raw = window.localStorage.getItem(NOTIFY_KEY);
    const p = raw ? (JSON.parse(raw) as Partial<NotifySettings>) : {};
    return {
      system: typeof p.system === "boolean" ? p.system : fallback.system,
      showTitle: typeof p.showTitle === "boolean" ? p.showTitle : fallback.showTitle,
    };
  } catch {
    return fallback;
  }
}

export function saveNotify(s: NotifySettings): void {
  try {
    window.localStorage.setItem(NOTIFY_KEY, JSON.stringify(s));
  } catch {
    // Ignore storage failure.
  }
}

export function badgeCounts(snapshot: ActivityMap, read: ReadMap): { attention: number; error: number; unread: number } {
  let attention = 0;
  let error = 0;
  let unread = 0;
  for (const [id, e] of Object.entries(snapshot)) {
    const s = rowState(e, read[id]);
    if (s === "approval") attention++;
    else if (s !== "running" && e.done_at && read[id] && e.done_at > read[id]) {
      if (e.status === "error") error++;
      else unread++;
    }
  }
  return { attention: Math.min(attention, 999), error: Math.min(error, 999), unread: Math.min(unread, 999) };
}

export function titleWithUnread(current: string, unread: number): string {
  const base = current.replace(/^\(\d+\) /, "");
  return unread > 0 ? `(${unread}) ${base}` : base;
}

export function pageTitle(name: string, fallback: string, unread: number): string {
  const base = name.replace(/\s+/g, " ").trim() || fallback.replace(/^\(\d+\) /, "");
  return unread > 0 ? `(${unread}) ${base}` : base;
}

export function shortTitle(title: string, max = 40): string {
  const t = title.replace(/\s+/g, " ").trim();
  return t.length > max ? `${t.slice(0, max - 1)}…` : t;
}
