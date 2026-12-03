"use client";

import {
  createContext,
  ReactNode,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MutableRefObject,
} from "react";
import { useQueryState } from "nuqs";
import { toast } from "sonner";

import { threadTitle } from "@/components/thread/history/projects";
import { useActivityT, type ActivityT } from "@/i18n/activity";
import { getDesktopShell } from "@/lib/desktop-shell";
import { useEngineReady } from "@/lib/engine-ready";
import {
  activityPollDelay,
  backoffDelay,
  badgeCounts,
  computeClockOffsetMs,
  computeFocusAction,
  DEFAULT_NOTIFY,
  DEFAULT_THREAD_RUN_STATE,
  deriveThreadRunState,
  hasJobStatusTransition,
  loadNotify,
  loadRead,
  needsBackgroundPolling,
  pageTitle,
  parseAndHandleSse,
  performActivityRefresh,
  rowState,
  saveNotify,
  saveRead,
  SHELL_DEFAULT_NOTIFY,
  shortTitle,
  type ActivityEvent,
  type ActivityMap,
  type FocusEntry,
  type FocusJob,
  type FocusMarker,
  type NotifySettings,
  type ReadMap,
  type RefreshOpts,
  type RowState,
  type ThreadRunState,
  type TransportDeps,
  type TransportRuntime,
} from "@/lib/thread-activity";
import { useTitleOverrideVersion } from "@/lib/session-title";
import { titleWithDigest } from "@/lib/thread-digest";
import { useStreamContext } from "./Stream";
import { useThreads } from "./Thread";

const NOTIFY_GAP_MS = 15_000;
const MERGE_ABOVE = 3;
const TOAST_MS = 10_000;
const SSE_ERROR_GRACE_MS = 10_000;
const SSE_SILENCE_MS = 30_000;
const FOCUS_STALE_RESYNC_MS = 60_000;

interface ThreadActivityContextType {
  rowStateOf: (threadId: string) => RowState;
  unreadOf: (threadId: string) => boolean;
  notify: NotifySettings;
  setNotify: (patch: Partial<NotifySettings>) => Promise<void>;
  focus: FocusEntry | null;
  jobsSignal: number;
  goalSignal: number;
  clockOffsetMs: number;
  refreshFocus: () => Promise<void>;
}

const ThreadActivityContext = createContext<ThreadActivityContextType>({
  rowStateOf: () => "idle",
  unreadOf: () => false,
  notify: { system: false, showTitle: true },
  setNotify: async () => {},
  focus: null,
  jobsSignal: 0,
  goalSignal: 0,
  clockOffsetMs: 0,
  refreshFocus: async () => {},
});

function viewingWindow(): boolean {
  return document.visibilityState === "visible" && document.hasFocus();
}

function eventText(t: ActivityT, e: ActivityEvent, title: string | null): { text: string; detail?: string } {
  switch (e.kind) {
    case "approval":
      return { text: title ? t("activity.needsApproval", { title }) : t("activity.needsApprovalAnon") };
    case "error":
      return { text: title ? t("activity.failed", { title }) : t("activity.failedAnon") };
    case "autosearchDone":
      return { text: t("activity.autosearchDone"), detail: title ?? undefined };
    case "autosearchInterrupted":
      return { text: t("activity.autosearchInterrupted"), detail: title ?? undefined };
    default:
      return { text: title ? t("activity.done", { title }) : t("activity.doneAnon") };
  }
}

function dispatchSystemNotifications(opts: {
  events: ActivityEvent[];
  t: ActivityT;
  notify: NotifySettings;
  titleOf: (id: string) => string | null;
  open: (id: string) => void;
  lastNotified: Map<string, number>;
}): void {
  const { events, t, notify, titleOf, open, lastNotified } = opts;
  const shell = getDesktopShell();
  if ((shell && !shell.notify) || !notify.system || viewingWindow()) return;
  if (!shell && (typeof Notification === "undefined" || Notification.permission !== "granted")) return;
  const now = Date.now();
  const due = events.filter(
    (e) => e.kind === "approval" || now - (lastNotified.get(e.threadId) ?? 0) >= NOTIFY_GAP_MS,
  );
  for (const e of due.slice(0, MERGE_ABOVE)) {
    lastNotified.set(e.threadId, now);
    const { text, detail } = eventText(t, e, notify.showTitle ? titleOf(e.threadId) : null);
    const body = detail ? `${text} · ${detail}` : text;
    if (shell?.notify) {
      void shell.notify({ title: "MSRyzen", body, threadId: e.threadId, tag: `thread-${e.threadId}` }).catch(() => {});
      continue;
    }
    try {
      const n = new Notification("MSRyzen", { body, tag: `msryzen-thread-${e.threadId}` });
      n.onclick = () => {
        window.focus();
        open(e.threadId);
        n.close();
      };
    } catch {
      // Ignore Web Notification failures on unsupported environments.
    }
  }
}

function connectSseStream(args: {
  deps: TransportDeps;
  rt: TransportRuntime;
  resetSilenceWatch: () => void;
  refreshActivity: (opts: RefreshOpts) => Promise<void>;
  runPollTick: () => Promise<void>;
  scheduleReconnect: () => void;
}): void {
  const { deps, rt, resetSilenceWatch, refreshActivity, runPollTick, scheduleReconnect } = args;
  if (rt.stopped || typeof EventSource === "undefined") return;
  rt.es?.close();
  const qs = deps.graphId ? `?graph_id=${encodeURIComponent(deps.graphId)}` : "";
  const source = new EventSource(`/api/thread-events${qs}`);
  rt.es = source;
  source.onopen = () => {
    if (rt.stopped || rt.es !== source) return;
    clearTimeout(rt.graceTimer);
    rt.graceTimer = undefined;
    clearTimeout(rt.reconnectTimer);
    rt.reconnectTimer = undefined;
    rt.sseFailures = 0;
    const recovering = rt.pollingMode || rt.wasDisconnected;
    rt.pollingMode = false;
    rt.wasDisconnected = false;
    clearTimeout(rt.pollTimer);
    rt.pollTimer = undefined;
    resetSilenceWatch();
    if (recovering) void refreshActivity({ full: true, includeFocus: Boolean(deps.getThreadId()) });
  };
  source.addEventListener("heartbeat", () => {
    if (rt.es === source) resetSilenceWatch();
  });
  source.onmessage = (ev) => {
    if (!rt.stopped && rt.es === source) parseAndHandleSse({ raw: ev.data, deps, resetSilenceWatch, refreshActivity });
  };
  source.onerror = () => {
    if (rt.stopped || rt.es !== source) return;
    source.close();
    rt.es = null;
    clearTimeout(rt.silenceTimer);
    rt.wasDisconnected = true;
    if (!rt.pollingMode && rt.graceTimer === undefined) {
      rt.graceTimer = setTimeout(() => {
        rt.graceTimer = undefined;
        if (rt.stopped || !rt.wasDisconnected) return;
        rt.pollingMode = true;
        void runPollTick();
      }, SSE_ERROR_GRACE_MS);
    }
    scheduleReconnect();
  };
}

function createActivityTransport(
  deps: TransportDeps,
  onRefreshFocusRef?: MutableRefObject<() => Promise<void>>,
): () => void {
  const rt: TransportRuntime = {
    stopped: false, inflight: false, queued: null, es: null,
    pollingMode: typeof EventSource === "undefined", wasDisconnected: false,
    sseFailures: 0, lastFullAt: Date.now(), lastFetchedAt: 0,
    pollTimer: undefined, graceTimer: undefined, silenceTimer: undefined, reconnectTimer: undefined,
  };
  const resetSilenceWatch = () => {
    clearTimeout(rt.silenceTimer);
    if (rt.stopped || rt.pollingMode || typeof EventSource === "undefined") return;
    rt.silenceTimer = setTimeout(() => {
      if (rt.stopped || rt.pollingMode) return;
      rt.pollingMode = true;
      rt.wasDisconnected = true;
      rt.es?.close();
      rt.es = null;
      void runPollTick();
      scheduleReconnect();
    }, SSE_SILENCE_MS);
  };
  const refreshActivity = (opts: RefreshOpts) => performActivityRefresh({ opts, deps, rt, resetSilenceWatch });
  const schedulePoll = () => {
    clearTimeout(rt.pollTimer);
    rt.pollTimer = undefined;
    if (rt.stopped || !rt.pollingMode) return;
    const waitingBg = needsBackgroundPolling(deps.focusRef.current, deps.snapRef.current);
    if (typeof EventSource !== "undefined" && !waitingBg) return;
    rt.pollTimer = setTimeout(() => {
      rt.pollTimer = undefined;
      void runPollTick();
    }, activityPollDelay({ visible: document.visibilityState === "visible", waitingBackground: waitingBg }));
  };
  rt.schedulePoll = schedulePoll;
  const runPollTick = async () => {
    if (rt.stopped || !rt.pollingMode) return;
    if (typeof EventSource === "undefined") {
      await refreshActivity({ full: false, includeFocus: Boolean(deps.getThreadId()) });
      schedulePoll();
      return;
    }
    if (!needsBackgroundPolling(deps.focusRef.current, deps.snapRef.current)) return;
    try {
      const res = await fetch("/api/activity-version");
      if (res.ok) {
        const data = (await res.json()) as { version?: number };
        if (typeof data.version === "number" && data.version !== deps.versionRef.current) {
          await refreshActivity({ full: false, includeFocus: Boolean(deps.getThreadId()) });
        }
      }
    } catch {
      // Retry on next fallback interval.
    }
    schedulePoll();
  };
  const scheduleReconnect = () => {
    clearTimeout(rt.reconnectTimer);
    if (rt.stopped || typeof EventSource === "undefined") return;
    const delay = backoffDelay(rt.sseFailures);
    rt.sseFailures += 1;
    rt.reconnectTimer = setTimeout(() => connectSseStream({ deps, rt, resetSilenceWatch, refreshActivity, runPollTick, scheduleReconnect }), delay);
  };
  const refreshFocusNow = () => refreshActivity({ full: false, includeFocus: Boolean(deps.getThreadId()) });
  const kickFocus = () => void refreshFocusNow();
  deps.kickFocusRef.current = kickFocus;
  if (onRefreshFocusRef) onRefreshFocusRef.current = refreshFocusNow;
  const onFocusOrVisible = () => {
    const id = deps.getThreadId();
    if (id) deps.markRead(id);
    if (typeof EventSource === "undefined" || rt.pollingMode || Date.now() - rt.lastFetchedAt >= FOCUS_STALE_RESYNC_MS) kickFocus();
  };
  const onVisibility = () => {
    if (document.visibilityState === "visible") onFocusOrVisible();
  };
  window.addEventListener("focus", onFocusOrVisible);
  document.addEventListener("visibilitychange", onVisibility);
  const offShell = getDesktopShell()?.onActivityChanged?.(kickFocus);
  void refreshActivity({ full: true, includeFocus: Boolean(deps.getThreadId()) });
  connectSseStream({ deps, rt, resetSilenceWatch, refreshActivity, runPollTick, scheduleReconnect });
  return () => {
    rt.stopped = true;
    rt.es?.close();
    clearTimeout(rt.pollTimer);
    clearTimeout(rt.graceTimer);
    clearTimeout(rt.silenceTimer);
    clearTimeout(rt.reconnectTimer);
    offShell?.();
    deps.kickFocusRef.current = () => {};
    if (onRefreshFocusRef) onRefreshFocusRef.current = async () => {};
    window.removeEventListener("focus", onFocusOrVisible);
    document.removeEventListener("visibilitychange", onVisibility);
  };
}

function useTabTitleSync(threadId: string | null, unread: number): void {
  const { threads } = useThreads();
  const stream = useStreamContext();
  const baseTitle = useRef<string | null>(null);
  const titleVersion = useTitleOverrideVersion();
  const sessionName = useMemo(() => {
    if (!threadId) return "";
    const row = threads.find((x) => x.thread_id === threadId);
    const fromRow = row ? threadTitle(row) : "";
    if (fromRow && fromRow !== threadId) return fromRow;
    return titleWithDigest(stream.threadDigest ?? null, stream.messages ?? [], threadId);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- titleVersion bumps when session title override changes
  }, [threadId, threads, stream.threadDigest, stream.messages, titleVersion]);

  useEffect(() => {
    if (baseTitle.current === null) baseTitle.current = document.title.replace(/^\(\d+\) /, "");
    document.title = pageTitle(sessionName, baseTitle.current, unread);
  }, [unread, sessionName]);
}

function useActivityAnnouncer(
  live: MutableRefObject<{ notify: NotifySettings; t: ActivityT; setThreadId: (id: string) => unknown }>,
) {
  const { threads } = useThreads();
  const threadsRef = useRef(threads);
  threadsRef.current = threads;
  const lastNotified = useRef(new Map<string, number>());

  const titleOf = useCallback((id: string) => {
    const th = threadsRef.current.find((x) => x.thread_id === id);
    const raw = th ? threadTitle(th) : "";
    return raw && raw !== id ? shortTitle(raw) : null;
  }, []);

  return useCallback(
    (events: ActivityEvent[]) => {
      const { t: tr, notify: cfg, setThreadId: selectThread } = live.current;
      const open = (id: string) => void selectThread(id);
      if (events.length > MERGE_ABOVE) {
        toast(tr("activity.many", { n: events.length }), {
          id: "thread-activity-many",
          duration: TOAST_MS,
          action: { label: tr("activity.view"), onClick: () => open(events[0].threadId) },
        });
      } else {
        for (const e of events) {
          const { text, detail } = eventText(tr, e, titleOf(e.threadId));
          const show = e.kind === "error" ? toast.error : e.kind === "approval" ? toast.warning : toast;
          show(text, {
            id: `thread-activity-${e.threadId}`,
            description: detail,
            duration: TOAST_MS,
            action: { label: tr("activity.view"), onClick: () => open(e.threadId) },
          });
        }
      }
      dispatchSystemNotifications({ events, t: tr, notify: cfg, titleOf, open, lastNotified: lastNotified.current });
    },
    [live, titleOf],
  );
}

function useActivityLifecycleEffects(args: {
  threadId: string | null;
  isLoading: boolean;
  snapshot: ActivityMap;
  read: ReadMap;
  polledRef: MutableRefObject<boolean>;
  focusRef: MutableRefObject<FocusEntry | null>;
  prevFocusMarkerRef: MutableRefObject<FocusMarker | null>;
  prevFocusJobsRef: MutableRefObject<FocusJob[] | undefined>;
  joinedRunIdsRef: MutableRefObject<Set<string>>;
  streamedRunIdsRef: MutableRefObject<Set<string>>;
  kickFocusRef: MutableRefObject<() => void>;
  setFocus: (focus: FocusEntry | null) => void;
  markRead: (id: string) => void;
}): void {
  const {
    threadId, isLoading, snapshot, read, polledRef, focusRef,
    prevFocusMarkerRef, prevFocusJobsRef, joinedRunIdsRef, streamedRunIdsRef, kickFocusRef, setFocus, markRead,
  } = args;

  const prevThreadRef = useRef<string | null>(threadId);
  useEffect(() => {
    if (prevThreadRef.current === threadId) return;
    prevThreadRef.current = threadId;
    joinedRunIdsRef.current.clear();
    streamedRunIdsRef.current.clear();
    prevFocusMarkerRef.current = null;
    prevFocusJobsRef.current = undefined;
    focusRef.current = null;
    setFocus(null);
    if (threadId) {
      markRead(threadId);
      kickFocusRef.current();
    }
  }, [threadId, markRead, setFocus, focusRef, kickFocusRef, prevFocusMarkerRef, prevFocusJobsRef, joinedRunIdsRef, streamedRunIdsRef]);

  const prevLoadingRef = useRef(isLoading);
  useEffect(() => {
    if (isLoading) {
      const segRunId = focusRef.current?.active_run?.run_id ?? focusRef.current?.segment?.run_id;
      if (segRunId) streamedRunIdsRef.current.add(segRunId);
    } else if (prevLoadingRef.current) {
      kickFocusRef.current();
    }
    prevLoadingRef.current = isLoading;
  }, [isLoading, focusRef, kickFocusRef, streamedRunIdsRef]);

  const badgeSent = useRef<string | null>(null);
  useEffect(() => {
    const shell = getDesktopShell();
    if (!shell?.setBadge || !polledRef.current) return;
    const c = badgeCounts(snapshot, read);
    const key = `${c.attention}/${c.error}/${c.unread}`;
    if (key === badgeSent.current) return;
    badgeSent.current = key;
    shell.setBadge(c).catch(() => { badgeSent.current = null; });
  }, [snapshot, read, polledRef]);
}

export function ThreadActivityProvider({ children }: { children: ReactNode }) {
  const t = useActivityT();
  const { engine } = useEngineReady();
  const { isLoading, joinStream, refreshHistory } = useStreamContext();
  const [threadId, setThreadId] = useQueryState("threadId");
  const [assistantId] = useQueryState("assistantId");
  const graphId = assistantId || process.env.NEXT_PUBLIC_ASSISTANT_ID || "";

  const [snapshot, setSnapshot] = useState<ActivityMap>({});
  const [read, setRead] = useState<ReadMap>({});
  const [focus, setFocus] = useState<FocusEntry | null>(null);
  const [jobsSignal, setJobsSignal] = useState(0);
  const [goalSignal, setGoalSignal] = useState(0);
  const [clockOffsetMs, setClockOffsetMs] = useState(0);
  const [notify, setNotifyState] = useState<NotifySettings>({ system: false, showTitle: true });

  const snapRef = useRef<ActivityMap>({});
  const readRef = useRef<ReadMap>({});
  const focusRef = useRef<FocusEntry | null>(null);
  const nowRef = useRef<string | null>(null);
  const sinceRef = useRef<string | null>(null);
  const versionRef = useRef<number | null>(null);
  const polledRef = useRef(false);
  const joinedRunIdsRef = useRef(new Set<string>());
  const streamedRunIdsRef = useRef(new Set<string>());
  const prevFocusMarkerRef = useRef<FocusMarker | null>(null);
  const prevFocusJobsRef = useRef<FocusJob[] | undefined>(undefined);
  const kickFocusRef = useRef<() => void>(() => {});
  const refreshFocusNowRef = useRef<() => Promise<void>>(async () => {});
  const live = useRef({ threadId, notify, t, setThreadId, isLoading, joinStream, refreshHistory });
  live.current = { threadId, notify, t, setThreadId, isLoading, joinStream, refreshHistory };
  const announce = useActivityAnnouncer(live);

  useEffect(() => {
    readRef.current = loadRead();
    setRead(readRef.current);
    setNotifyState(loadNotify(getDesktopShell()?.notify ? SHELL_DEFAULT_NOTIFY : DEFAULT_NOTIFY));
  }, []);

  const commitRead = useCallback((next: ReadMap) => {
    if (next === readRef.current) return;
    readRef.current = next;
    setRead(next);
    saveRead(next);
  }, []);

  const markRead = useCallback(
    (id: string) => {
      const now = nowRef.current;
      if (!now) return;
      const done = snapRef.current[id]?.done_at;
      const at = done && done > now ? done : now;
      if (readRef.current[id] && readRef.current[id] >= at) return;
      commitRead({ ...readRef.current, [id]: at });
    },
    [commitRead],
  );

  const handleFocusUpdate = useCallback((nextFocus: FocusEntry, expectedThreadId: string, topic?: string) => {
    if (live.current.threadId !== expectedThreadId || nextFocus.thread_id !== expectedThreadId) return;
    const prevJobs = prevFocusJobsRef.current;
    focusRef.current = nextFocus;
    setFocus(nextFocus);
    prevFocusJobsRef.current = nextFocus.jobs;
    if (topic !== "jobs" && hasJobStatusTransition(nextFocus.jobs ?? [], prevJobs)) setJobsSignal((n) => n + 1);
    const action = computeFocusAction({
      focus: nextFocus,
      isLoading: live.current.isLoading,
      joinedRunIds: joinedRunIdsRef.current,
      streamedRunIds: streamedRunIdsRef.current,
      prevMarker: prevFocusMarkerRef.current,
    });
    prevFocusMarkerRef.current = action.nextMarker;
    if (action.joinRunId && live.current.joinStream) void live.current.joinStream(action.joinRunId).catch(() => {});
    if (action.refreshHistory && live.current.refreshHistory) void live.current.refreshHistory().catch(() => {});
  }, []);

  const ready = engine === "ready";
  useEffect(() => {
    if (!ready) return;
    return createActivityTransport({
      graphId, getThreadId: () => live.current.threadId, viewingWindow,
      snapRef, readRef, focusRef, nowRef, sinceRef, versionRef, polledRef,
      commitRead, markRead, setSnapshot, handleFocusUpdate, announce,
      bumpJobs: () => setJobsSignal((n) => n + 1),
      bumpGoal: () => setGoalSignal((n) => n + 1),
      onServerNow: (now) => setClockOffsetMs(computeClockOffsetMs(now)),
      kickFocusRef,
    }, refreshFocusNowRef);
  }, [ready, graphId, announce, commitRead, handleFocusUpdate, markRead]);

  useActivityLifecycleEffects({
    threadId, isLoading, snapshot, read, polledRef, focusRef,
    prevFocusMarkerRef, prevFocusJobsRef, joinedRunIdsRef, streamedRunIdsRef, kickFocusRef, setFocus, markRead,
  });

  const rowStateOf = useCallback((id: string) => rowState(snapshot[id], read[id]), [snapshot, read]);
  const unreadOf = useCallback((id: string) => {
    const done = snapshot[id]?.done_at;
    return !!done && !!read[id] && done > read[id];
  }, [snapshot, read]);
  const unread = useMemo(() => Object.keys(snapshot).filter(unreadOf).length, [snapshot, unreadOf]);
  useTabTitleSync(threadId, unread);

  const setNotify = useCallback(async (patch: Partial<NotifySettings>) => {
    let next = { ...live.current.notify, ...patch };
    if (patch.system && !getDesktopShell() && typeof Notification !== "undefined" && Notification.permission !== "granted") {
      const result = Notification.permission === "denied" ? "denied" : await Notification.requestPermission();
      if (result !== "granted") next = { ...next, system: false };
    }
    saveNotify(next);
    setNotifyState(next);
  }, []);

  const refreshFocus = useCallback(() => refreshFocusNowRef.current(), []);

  const value = useMemo(
    () => ({ rowStateOf, unreadOf, notify, setNotify, focus, jobsSignal, goalSignal, clockOffsetMs, refreshFocus }),
    [rowStateOf, unreadOf, notify, setNotify, focus, jobsSignal, goalSignal, clockOffsetMs, refreshFocus],
  );
  return <ThreadActivityContext.Provider value={value}>{children}</ThreadActivityContext.Provider>;
}

// eslint-disable-next-line react-refresh/only-export-components -- context accessor hook shared with provider
export function useThreadActivity(): ThreadActivityContextType {
  return useContext(ThreadActivityContext);
}

// eslint-disable-next-line react-refresh/only-export-components -- derived selector hook shared with provider
export function useThreadRunState(): ThreadRunState {
  const { focus } = useThreadActivity();
  return useMemo(() => (focus ? deriveThreadRunState(focus) : DEFAULT_THREAD_RUN_STATE), [focus]);
}
