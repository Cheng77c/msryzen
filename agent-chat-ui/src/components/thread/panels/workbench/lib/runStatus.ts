// What the workbench says for each backend node status.
//
// One table, so the canvas card, the inspector head and the run list cannot
// disagree, and so a status the backend adds without a word here is caught by
// runStatus.test.ts instead of reaching the screen as raw English.

import type { VisibleKey } from "@/i18n/workbench-visible";

/** Every status a node can carry: runtime/models.py `NodeStatus`, plus
 *  SUBMIT_FAILED, which dag_runner settles a step on when it never started. */
export const BACKEND_RUN_STATUSES = [
  "DRAFT",
  "PENDING",
  "RUNNING",
  "CANCEL_REQUESTED",
  "COMPLETED",
  "FAILED",
  "SUBMIT_FAILED",
  "CANCELLED",
  "DATASET",
] as const;

export const RUN_STATUS_LABEL_KEY: Record<string, VisibleKey> = {
  DRAFT: "wbv.status.draft",
  DATASET: "wbv.status.dataset",
  PENDING: "wbv.status.queued",
  PENDING_RESOURCE: "wbv.status.waitingResource",
  QUEUED: "wbv.status.queued",
  RUNNING: "wbv.status.running",
  CANCEL_REQUESTED: "wbv.status.stopping",
  COMPLETED: "wbv.status.done",
  FAILED: "wbv.status.failed",
  SUBMIT_FAILED: "wbv.status.submitFailed",
  // Not a NodeStatus: a step the run never reached, which has no node (PF-3).
  SKIPPED: "wbv.status.skipped",
  CANCELLED: "wbv.status.cancelled",
  // Not NodeStatuses: run states (runs.state). A run the backend's stop or crash interrupted
  // (L3 §2.2), and one that waits for the user's decision.
  INTERRUPTED: "wbv.status.interrupted",
  NEEDS_DECISION: "wbv.status.needsDecision",
  // Not a NodeStatus: a fan-out step part way through (DESIGN table C5), named by the back end's step state.
  PARTIAL: "wbv.status.partial",
};

/** The status a card or chip should word. PENDING that waits for room on the
 *  host (`queued`, N25) is a display-only status of its own, so "queued behind
 *  other work" and "not started yet" read differently. It is never sent to or
 *  read from the backend: logic keeps reading the raw status. */
export function displayStatus(status: string | null, queued?: boolean): string | null {
  return status === "PENDING" && queued ? "PENDING_RESOURCE" : status;
}

/** Statuses of `statuses` the table has no label for. */
export function unmappedStatuses(statuses: readonly string[]): string[] {
  return statuses.filter((s) => !(s in RUN_STATUS_LABEL_KEY));
}

type T = (key: VisibleKey, params?: Record<string, string | number>) => string;

/** The label of one status; an unknown one is named as unknown, not echoed. */
export function runStatusLabel(status: string, t: T): string {
  const key = RUN_STATUS_LABEL_KEY[status];
  return key ? t(key) : t("wbv.status.unknown", { status });
}

/** Statuses that carry a written reason: the failed ones, and a step skipped
 *  because something before it was refused. */
export const REASON_STATUSES: ReadonlySet<string> = new Set(["FAILED", "SUBMIT_FAILED", "SKIPPED"]);
export const FAILED_STATUSES: ReadonlySet<string> = new Set(["FAILED", "SUBMIT_FAILED"]);
export const LIVE_STATUSES: ReadonlySet<string> = new Set([
  "RUNNING",
  "PENDING",
  "QUEUED",
  "CANCEL_REQUESTED",
]);
