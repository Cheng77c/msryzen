"use client";

import { useEffect, useState } from "react";

import { useT, type Translator } from "@/i18n";
import { useDemoQueueT, type DemoQueueT } from "@/i18n/demo-queue";
import { resolveBrowserApiBase } from "@/lib/backend-url";
import type { ActivityResponse } from "@/lib/thread-activity";

const POLL_MS = 800;
const ORDINARY_POLL_MS = 2000;
/** Idle answers tolerated before the follow-up was ever queued: the first check can beat the enqueue. */
const EARLY_IDLE_CHECKS = 5;
/** Post-dequeue /thread-activity checks so a run queued after handoff is still detected. */
const POST_DEQUEUE_CHECKS = 3;
/** Consecutive pending polls required before showing the waiting notice; a run is briefly pending at start. */
const PENDING_POLLS = 2;

type Notice =
  | { threadId: string; kind: "demo"; ahead: number; limit: number | null }
  | { threadId: string; kind: "pending" };

type DemoQueueNoticeProps = {
  threadId: string | null;
  isLoading: boolean;
};

type DemoQueuePayload = {
  status?: unknown;
  ahead?: unknown;
  limit?: unknown;
};

type QueuePollState = {
  ordinary: boolean;
  wasQueued: boolean;
  dequeued: boolean;
  idleChecks: number;
  postDequeueChecks: number;
  pendingPolls: number;
};

function shouldContinueActivityCheck(
  state: QueuePollState,
  runStatus: "pending" | "running" | null,
): boolean {
  if (runStatus === "running") return false;
  if (state.dequeued) return state.postDequeueChecks++ < POST_DEQUEUE_CHECKS;
  return !state.wasQueued && ++state.idleChecks < EARLY_IDLE_CHECKS;
}

function noticeMessage(notice: Notice, t: Translator, tQueue: DemoQueueT): string {
  if (notice.kind === "pending") return tQueue("demo.runPending");
  if (notice.limit != null) {
    return tQueue("demo.queuedFollowup", { count: notice.ahead, limit: notice.limit });
  }
  return t("demo.queued", { count: notice.ahead });
}

async function readDemoQueue(
  base: string,
  encodedId: string,
  threadId: string,
  signal: AbortSignal,
): Promise<{ status: string | null; notice: Notice | null }> {
  const response = await fetch(`${base}/demo-presets/queue/${encodedId}`, {
    cache: "no-store",
    signal,
  });
  if (!response.ok) throw new Error("queue status unavailable");
  const payload = (await response.json()) as DemoQueuePayload;
  const status = typeof payload.status === "string" ? payload.status : null;
  const isQueued = status === "queued" && Number.isInteger(payload.ahead) && (payload.ahead as number) >= 0;
  if (!isQueued) return { status, notice: null };
  return {
    status,
    notice: {
      threadId,
      kind: "demo",
      ahead: payload.ahead as number,
      limit: Number.isInteger(payload.limit) ? (payload.limit as number) : null,
    },
  };
}

async function readFocusRunStatus(
  base: string,
  encodedId: string,
  signal: AbortSignal,
): Promise<"pending" | "running" | null> {
  const response = await fetch(`${base}/thread-activity?thread_id=${encodedId}`, {
    cache: "no-store",
    signal,
  });
  if (!response.ok) return null;
  const payload = (await response.json()) as ActivityResponse;
  const status = payload.focus?.run_status;
  return status === "pending" || status === "running" ? status : null;
}

async function stepQueuePoll(
  req: { base: string; encodedId: string; threadId: string; signal: AbortSignal },
  state: QueuePollState,
): Promise<{ notice: Notice | null; keepChecking: boolean }> {
  let next: Notice | null = null;
  if (!state.ordinary && !state.dequeued) {
    const queueResult = await readDemoQueue(req.base, req.encodedId, req.threadId, req.signal);
    if (queueResult.status === "ordinary") state.ordinary = true;
    if (queueResult.notice) {
      state.wasQueued = true;
      next = queueResult.notice;
    } else if (state.wasQueued) {
      state.dequeued = true;
    }
  }
  if (next) {
    state.pendingPolls = 0;
    return { notice: next, keepChecking: true };
  }
  const runStatus = await readFocusRunStatus(req.base, req.encodedId, req.signal);
  state.pendingPolls = runStatus === "pending" ? state.pendingPolls + 1 : 0;
  if (state.pendingPolls >= PENDING_POLLS) next = { threadId: req.threadId, kind: "pending" };
  return {
    notice: next,
    keepChecking: Boolean(next) || runStatus === "pending" || shouldContinueActivityCheck(state, runStatus),
  };
}

/**
 * Tells the user when their request is waiting for capacity:
 * - a demo follow-up held by the demo scheduler (`/demo-presets/queue/{id}`);
 * - any conversation whose newest run is `pending` with none `running` (`/thread-activity`).
 */
export function DemoQueueNotice({ threadId, isLoading }: DemoQueueNoticeProps) {
  const t = useT();
  const tQueue = useDemoQueueT();
  const [notice, setNotice] = useState<Notice | null>(null);

  useEffect(() => {
    if (!threadId || !isLoading) {
      setNotice(null);
      return;
    }
    const currentThread = threadId;
    const req = {
      base: resolveBrowserApiBase() || "/api",
      encodedId: encodeURIComponent(currentThread),
      threadId: currentThread,
    };
    const state: QueuePollState = {
      ordinary: false, wasQueued: false, dequeued: false, idleChecks: 0, postDequeueChecks: 0, pendingPolls: 0,
    };
    let active = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const controller = new AbortController();

    async function poll() {
      try {
        const result = await stepQueuePoll({ ...req, signal: controller.signal }, state);
        if (!active) return;
        setNotice(result.notice);
        if (result.keepChecking) {
          timer = setTimeout(poll, result.notice?.kind === "pending" ? ORDINARY_POLL_MS : POLL_MS);
        }
      } catch {
        if (active) setNotice(null);
      }
    }

    void poll();
    return () => {
      active = false;
      controller.abort();
      if (timer) clearTimeout(timer);
    };
  }, [threadId, isLoading]);

  if (!isLoading || !notice || notice.threadId !== threadId) return null;
  return <p role="status" className="text-sm text-fg-muted">{noticeMessage(notice, t, tQueue)}</p>;
}
