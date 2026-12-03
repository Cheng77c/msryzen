import { useCallback, useEffect, useRef, useState } from "react";

import { apiError } from "@/lib/api-error";
import { resolveBrowserApiBase } from "@/lib/backend-url";

import { TERMINAL } from "./utils";

export const JOB_LOG_POLL_MS = 2000;
export const JOB_LOG_TAIL_BYTES = 512 * 1024;
export const CANCELLABLE_JOB_STATES = new Set([
  "QUEUED",
  "RUNNING",
  "NEEDS_DECISION",
  "INTERRUPTED",
]);

export interface JobLogResponse {
  lines: string[];
  offset: number;
  start?: number;
  done: boolean;
  status?: string | null;
  size?: number;
  has_more_before?: boolean;
  reset?: boolean;
  busy?: boolean;
  partial_tail?: boolean;
  file_token?: string;
}

export interface JobLogState {
  lines: string[];
  done: boolean;
  loading: boolean;
  error: string | null;
}

function apiBase(): string {
  return resolveBrowserApiBase() || "/api";
}

function parseIsoMs(iso: string | null | undefined): number | null {
  if (!iso) return null;
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? ms : null;
}

function formatHms(totalSeconds: number): string {
  const sec = Math.max(0, Math.floor(totalSeconds));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function formatJobElapsed(
  startIso: string | null | undefined,
  endIso: string | null | undefined,
  nowMs: number,
): string {
  const startMs = parseIsoMs(startIso);
  if (startMs == null) return "00:00:00";
  const endMs = parseIsoMs(endIso);
  const effectiveNow = endMs ?? nowMs;
  return formatHms((effectiveNow - startMs) / 1000);
}

/**
 * Per-second job duration formatted as HH:MM:SS, adjusted by the server clock
 * offset supplied by `ThreadActivity`. Frozen once the job reaches terminal/ended.
 */
export function useCorrectedElapsed(
  startIso: string | null | undefined,
  endIso: string | null | undefined,
  state: string,
  clockOffsetMs: number,
): string {
  const stopped = TERMINAL.has(state) || Boolean(endIso);
  const compute = useCallback(
    () => formatJobElapsed(startIso, endIso, Date.now() + clockOffsetMs),
    [startIso, endIso, clockOffsetMs],
  );
  const [text, setText] = useState<string>(compute);

  useEffect(() => {
    setText(compute());
    if (stopped || !startIso) return;
    const id = setInterval(() => setText(compute()), 1000);
    return () => clearInterval(id);
  }, [compute, stopped, startIso]);

  return text;
}

export async function cancelJob(runId: string, threadId?: string | null): Promise<void> {
  const payload = threadId ? { thread_id: threadId } : {};
  const res = await fetch(`${apiBase()}/jobs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    throw new Error(apiError(body, `HTTP ${res.status}`));
  }
}

async function fetchJobLogPage(opts: {
  jobId: string;
  threadId?: string | null;
  offset: number;
  fileToken: string | null;
  signal: AbortSignal;
}): Promise<JobLogResponse> {
  const params = new URLSearchParams({
    id: opts.jobId,
    offset: String(opts.offset),
    tail: String(JOB_LOG_TAIL_BYTES),
  });
  if (opts.threadId) params.set("thread_id", opts.threadId);
  if (opts.fileToken) params.set("file_token", opts.fileToken);
  const res = await fetch(`${apiBase()}/job-log?${params.toString()}`, {
    cache: "no-store",
    signal: opts.signal,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    throw new Error(apiError(body, `HTTP ${res.status}`));
  }
  return (await res.json()) as JobLogResponse;
}

const INITIAL_LOG_STATE: JobLogState = {
  lines: [],
  done: false,
  loading: false,
  error: null,
};

/**
 * Incrementally polls `GET /job-log` at 2s intervals only while the log viewer
 * is open and the tab is active. Pauses on `document.hidden` and stops permanently once `done`.
 */
export function useJobLog(
  jobId: string | null,
  active: boolean,
  threadId?: string | null,
): JobLogState {
  const [state, setState] = useState<JobLogState>(INITIAL_LOG_STATE);
  const cursorRef = useRef({ offset: 0, token: null as string | null, done: false });
  const inFlightRef = useRef(false);

  useEffect(() => {
    cursorRef.current = { offset: 0, token: null, done: false };
    inFlightRef.current = false;
    setState(jobId ? { lines: [], done: false, loading: true, error: null } : INITIAL_LOG_STATE);
  }, [jobId, threadId]);

  useEffect(() => {
    if (!jobId || !active || cursorRef.current.done) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const ac = new AbortController();

    const clearTimer = () => {
      if (timer != null) {
        clearTimeout(timer);
        timer = null;
      }
    };

    const schedule = () => {
      clearTimer();
      if (!alive || cursorRef.current.done || document.hidden) return;
      timer = setTimeout(() => void poll(), JOB_LOG_POLL_MS);
    };

    const poll = async () => {
      if (!alive || cursorRef.current.done || document.hidden || inFlightRef.current) return;
      inFlightRef.current = true;
      try {
        const cur = cursorRef.current;
        const page = await fetchJobLogPage({
          jobId,
          threadId,
          offset: cur.offset,
          fileToken: cur.token,
          signal: ac.signal,
        });
        if (!alive) return;
        const nextLines = Array.isArray(page.lines) ? page.lines : [];
        const isDone = Boolean(page.done);
        cursorRef.current = {
          offset: typeof page.offset === "number" ? page.offset : cur.offset,
          token: page.file_token ?? cur.token,
          done: isDone,
        };
        setState((prev) => ({
          lines: page.reset ? nextLines : [...prev.lines, ...nextLines],
          done: isDone,
          loading: false,
          error: null,
        }));
      } catch (err) {
        if (!alive || ac.signal.aborted) return;
        const msg = err instanceof Error ? err.message : String(err);
        setState((prev) => ({ ...prev, loading: false, error: msg }));
      } finally {
        inFlightRef.current = false;
        schedule();
      }
    };

    const onVisibility = () => {
      if (document.hidden) clearTimer();
      else void poll();
    };

    document.addEventListener("visibilitychange", onVisibility);
    if (!document.hidden) void poll();
    return () => {
      alive = false;
      clearTimer();
      ac.abort();
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [jobId, active, threadId]);

  return state;
}
